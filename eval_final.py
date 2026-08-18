#!/usr/bin/env python
"""
Final Evaluation: base vs fine-tuned on glaive held-out validation set.

Uses 500 samples from val.jsonl (not in training data).
Measures function name accuracy + argument accuracy.

Usage:
    python eval_final.py                 # full 500 samples
    python eval_final.py --base-only      # base model only
"""

import json, re, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from modelscope import snapshot_download

ADAPTER_PATH = Path(__file__).parent / "checkpoints" / "final_adapter"
EVAL_FILE = Path(__file__).parent / "data" / "eval.jsonl"
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def get_prompt_and_expected(sample: dict):
    """Extract prompt (all but last assistant turn) and expected FC JSON.

    Sample format: {"messages": [..., {"role":"assistant", "content":"<functioncall>..."}]}
    """
    messages = sample["messages"]
    # Build prompt from all messages EXCEPT the last assistant turn
    text = ""
    for msg in messages[:-1]:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            text += f"<|im_start|>system\n{content}<|im_end|>\n"
        elif role == "user":
            text += f"<|im_start|>user\n{content}<|im_end|>\n"
        elif role == "assistant":
            text += f"<|im_start|>assistant\n{content}<|im_end|>\n"

    # Last message = expected assistant response with <functioncall>
    last_msg = messages[-1]
    expected_text = last_msg["content"] if last_msg["role"] == "assistant" else ""
    expected = extract_fc_json(expected_text)

    if expected is None:
        return None, None

    text += "<|im_start|>assistant\n"
    return text, expected


def _parse_fc_json(raw: str) -> dict | None:
    """Parse function call JSON, handling single-quoted args (glaive quirk)."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        import ast
        try:
            return ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return None


def extract_fc_json(output: str) -> dict | None:
    """Extract function call JSON from model output."""
    # Format 1: <functioncall> {"name": "...", ...}
    m = re.search(r'<functioncall>\s*(\{.*\})', output, re.DOTALL)
    if m:
        result = _parse_fc_json(m.group(1))
        if result: return result

    # Format 2: bare JSON — {"name": "func", "arguments": {...}}
    # (Base model outputs this format)
    for m in re.finditer(r'\{\s*"name"\s*:', output):
        start = m.start()
        depth = 0
        for i, ch in enumerate(output[start:], start):
            if ch == '{': depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    result = _parse_fc_json(output[start:i+1])
                    if result: return result
                    break
        break  # only try first match

    return None


def score_function_call(predicted: dict | None, expected: dict | None) -> dict:
    """Score predicted function call against expected.

    Returns {func_correct, arg_score, exact_match, predicted_func, expected_func}
    """
    if predicted is None:
        return {"func_correct": False, "arg_score": 0.0, "exact_match": False,
                "predicted_func": None, "expected_func": expected.get("name") if expected else None}

    if expected is None:
        return {"func_correct": False, "arg_score": 0.0, "exact_match": False,
                "predicted_func": predicted.get("name"), "expected_func": None}

    pred_name = predicted.get("name", "")
    exp_name = expected.get("name", "")
    func_correct = pred_name == exp_name

    # Argument scoring
    pred_args = predicted.get("arguments", {})
    exp_args = expected.get("arguments", {})
    # Glaive stores arguments as single-quoted JSON string — parse it
    if isinstance(exp_args, str):
        import ast
        try: exp_args = ast.literal_eval(exp_args)
        except (ValueError, SyntaxError): exp_args = {}
    if isinstance(pred_args, str):
        import ast
        try: pred_args = ast.literal_eval(pred_args)
        except (ValueError, SyntaxError): pred_args = {}
    if not isinstance(pred_args, dict):
        pred_args = {}
    if not isinstance(exp_args, dict):
        exp_args = {}

    total = len(exp_args)
    if total == 0:
        arg_score = 1.0
    else:
        hits = 0
        for key, exp_val in exp_args.items():
            if key in pred_args:
                pred_val = str(pred_args[key]).lower()
                exp_val_str = str(exp_val).lower()
                # Loose match: exact or substring
                if pred_val == exp_val_str or exp_val_str in pred_val or pred_val in exp_val_str:
                    hits += 1
        arg_score = hits / total

    return {
        "func_correct": func_correct,
        "arg_score": round(arg_score, 3),
        "exact_match": func_correct and arg_score >= 1.0,
        "predicted_func": pred_name,
        "expected_func": exp_name,
    }


def load_model(use_adapter: bool = True):
    """Load 4-bit base + optionally attach LoRA adapter."""
    ms_id = "qwen/Qwen2.5-7B-Instruct"
    model_path = snapshot_download(ms_id)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, quantization_config=bnb_config, device_map="auto",
        trust_remote_code=True)

    if use_adapter and ADAPTER_PATH.exists():
        model = PeftModel.from_pretrained(model, str(ADAPTER_PATH))

    model.eval()
    return model, tokenizer


def load_eval_data():
    """Load held-out eval set and parse into (prompt, expected) pairs."""
    samples = []
    with open(EVAL_FILE, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                prompt, expected = get_prompt_and_expected(json.loads(line.strip()))
                if prompt and expected:
                    samples.append((prompt, expected))
    print(f"Loaded {len(samples)} evaluable samples from eval.jsonl")
    return samples


def run_eval(model, tokenizer, samples: list, label: str) -> dict:
    """Run evaluation on all samples."""
    results = []
    for i, (prompt, expected) in enumerate(samples):
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                           max_length=2048).to(model.device)
        input_len = inputs.input_ids.shape[1]

        t0 = time.perf_counter()
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=200, temperature=0,
                                     do_sample=False,
                                     pad_token_id=tokenizer.pad_token_id)
        elapsed = time.perf_counter() - t0

        output_text = tokenizer.decode(output[0][input_len:], skip_special_tokens=True)
        predicted = extract_fc_json(output_text)
        score = score_function_call(predicted, expected)

        results.append({
            "elapsed_s": round(elapsed, 1),
            **score,
        })

        if (i + 1) % 100 == 0:
            func_acc = sum(1 for r in results if r["func_correct"]) / len(results)
            print(f"  [{i+1}/{len(samples)}] func_acc={func_acc:.2%}")

    func_acc = sum(1 for r in results if r["func_correct"]) / len(results)
    arg_score = sum(r["arg_score"] for r in results) / len(results)
    exact = sum(1 for r in results if r["exact_match"]) / len(results)

    print(f"  -> func={func_acc:.2%}  arg_score={arg_score:.3f}  exact={exact:.2%}")
    return {
        "label": label, "num_samples": len(results),
        "function_accuracy": round(func_acc, 3),
        "argument_score": round(arg_score, 3),
        "exact_match": round(exact, 3),
        "results": results,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-only", action="store_true")
    args = parser.parse_args()

    samples = load_eval_data()
    summaries = []

    # ── Base ──
    print("\n[Base Model (4-bit, no adapter)]")
    model, tokenizer = load_model(use_adapter=False)
    s_base = run_eval(model, tokenizer, samples, "base_4bit")
    summaries.append(s_base)
    del model; torch.cuda.empty_cache()

    if not args.base_only:
        # ── Fine-tuned ──
        print("\n[Fine-tuned (4-bit + LoRA)]")
        model_ft, tokenizer_ft = load_model(use_adapter=True)
        s_ft = run_eval(model_ft, tokenizer_ft, samples, "finetuned_4bit")
        summaries.append(s_ft)
        del model_ft; torch.cuda.empty_cache()

    # ── Comparison ──
    if len(summaries) == 2:
        b, f = summaries
        print("\n" + "=" * 55)
        print("  glaive VALIDATION SET EVALUATION (500 samples)")
        print("=" * 55)
        print(f"  {'':<20} {'Base':>15} {'Fine-tuned':>15}")
        print(f"  {'':<20} {'-'*15} {'-'*15}")
        print(f"  {'Function accuracy':<20} {b['function_accuracy']:>14.1%} "
              f"{f['function_accuracy']:>14.1%}")
        print(f"  {'Argument score':<20} {b['argument_score']:>14.3f} "
              f"{f['argument_score']:>14.3f}")
        print(f"  {'Exact match':<20} {b['exact_match']:>14.1%} "
              f"{f['exact_match']:>14.1%}")
        print("=" * 55)

    with open(RESULTS_DIR / "eval_final.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to results/eval_final.json")


if __name__ == "__main__":
    main()
