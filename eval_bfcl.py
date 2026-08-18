#!/usr/bin/env python
"""
BFCL Evaluation using official test cases.

Evaluates function calling accuracy against BFCL v4 benchmarks:
  - simple_python: single function, correct selection required
  - multiple: multiple functions, pick the right one
  - parallel: multiple functions, call several in parallel

Output: function name accuracy + argument accuracy per category.

Usage:
    python eval_bfcl.py                    # full eval
    python eval_bfcl.py --quick             # 50-sample sanity check
    python eval_bfcl.py --base-only          # base model only
"""

import json, re, time, os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from modelscope import snapshot_download

ADAPTER_PATH = Path(__file__).parent / "checkpoints" / "final_adapter"
BFCL_DATA = Path(__file__).parent / "eval/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data"
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Test categories to evaluate
CATEGORIES = {
    "simple": "BFCL_v4_simple_python.json",
    "multiple": "BFCL_v4_multiple.json",
    "parallel": "BFCL_v4_parallel.json",
}


def load_bfcl(category: str):
    """Load BFCL test cases + ground truth."""
    data_file = BFCL_DATA / CATEGORIES[category]
    answer_file = BFCL_DATA / "possible_answer" / CATEGORIES[category]

    if not data_file.exists():
        print(f"  [WARN] {category}: data file not found, skipping")
        return []

    cases = []
    with open(data_file, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                cases.append(json.loads(line))

    answers = {}
    if answer_file.exists():
        with open(answer_file, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    a = json.loads(line)
                    answers[a["id"]] = a["ground_truth"]

    # Merge
    for c in cases:
        c["ground_truth"] = answers.get(c["id"], [])

    return cases


def build_prompt(test_case: dict) -> str:
    """Build Qwen chat-format prompt from BFCL test case."""
    functions = test_case["function"]
    messages = test_case["question"][0]  # first turn

    # System prompt with tools
    func_json = json.dumps(functions, indent=2, ensure_ascii=False)
    system = (
        f"You are a helpful assistant with access to functions. "
        f"Use them if required.\n\n"
        f"Available functions:\n{func_json}\n\n"
        f"For each function call, return a JSON object with function name "
        f"and arguments within <tool_call></tool_call> XML tags:\n"
        f'<tool_call>\n{{"name": <function-name>, "arguments": <args-json-object>}}\n</tool_call>'
    )

    text = f"<|im_start|>system\n{system}<|im_end|>\n"
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        text += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    text += "<|im_start|>assistant\n"
    return text


def extract_tool_calls(output: str) -> list[dict]:
    """Extract function calls from model output. Supports both formats."""
    # Format 1: <tool_call> JSON </tool_call> (Qwen FC format)
    pattern = r"<tool_call>\s*(.*?)\s*</tool_call>"
    matches = re.findall(pattern, output, re.DOTALL)
    if matches:
        result = []
        for m in matches:
            try:
                result.append(json.loads(m))
            except json.JSONDecodeError:
                pass
        if result:
            return result

    # Format 2: plain JSON { "name": "...", "arguments": {...} }
    m = re.search(r'\{.*"name"\s*:.*\}', output, re.DOTALL)
    if m:
        try:
            return [json.loads(m.group(0))]
        except json.JSONDecodeError:
            pass

    return []


def score_bfcl(predicted: list[dict], ground_truth: list[dict]) -> dict:
    """Score predicted function calls against BFCL ground truth.

    Returns: {function_match, arg_match, exact_match}
    """
    if not predicted or not ground_truth:
        return {"function_match": False, "arg_match": False, "exact_match": False}

    # Extract function names
    pred_funcs = [list(p.keys())[0] if isinstance(p, dict) and len(p) > 0
                  else p.get("name", "") for p in predicted]
    gt_funcs = [list(g.keys())[0] if isinstance(g, dict) and len(g) > 0 else ""
                for g in ground_truth]

    # Function name match
    func_match = set(pred_funcs) == set(gt_funcs)

    # Argument match (lenient: check if values are within allowed sets)
    arg_hits = 0
    arg_total = 0
    for gt in ground_truth:
        for func_name, params in gt.items():
            for param_name, allowed_values in params.items():
                arg_total += 1
                # Find this param in prediction
                for pred in predicted:
                    pred_args = None
                    if isinstance(pred, dict):
                        if func_name in pred:
                            pred_args = pred[func_name]
                        elif "arguments" in pred and pred.get("name") == func_name:
                            pred_args = pred["arguments"]
                    if pred_args and param_name in pred_args:
                        pred_val = str(pred_args[param_name]).lower()
                        allowed = [str(v).lower() for v in allowed_values]
                        # Allow empty string as wildcard match
                        if "" in [str(v) for v in allowed_values] or pred_val in allowed:
                            arg_hits += 1
                            break

    arg_match = arg_hits / arg_total if arg_total > 0 else True

    return {
        "function_match": func_match,
        "arg_match": arg_match >= 0.5,
        "arg_score": round(arg_match, 3),
        "exact_match": func_match and arg_match >= 1.0,
        "predicted_funcs": pred_funcs,
        "gt_funcs": gt_funcs,
    }


def load_model(use_adapter: bool = True):
    """Load 4-bit base model + optionally attach LoRA adapter.

    Both base and fine-tuned use 4-bit — fair comparison.
    """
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


def run_eval(model, tokenizer, cases: list, label: str, max_cases: int = None) -> dict:
    """Run BFCL evaluation."""
    if max_cases:
        cases = cases[:max_cases]

    results = []
    for i, case in enumerate(cases):
        prompt = build_prompt(case)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        input_len = inputs.input_ids.shape[1]

        t0 = time.perf_counter()
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=200, temperature=0,
                                     do_sample=False,
                                     pad_token_id=tokenizer.pad_token_id)
        elapsed = time.perf_counter() - t0

        output_text = tokenizer.decode(output[0][input_len:], skip_special_tokens=True)
        predicted = extract_tool_calls(output_text)
        score = score_bfcl(predicted, case.get("ground_truth", []))

        score["id"] = case["id"]
        score["elapsed_s"] = round(elapsed, 1)
        results.append(score)

        if (i + 1) % 20 == 0:
            func_acc = sum(1 for r in results if r["function_match"]) / len(results)
            print(f"  [{i+1}/{len(cases)}] func_acc={func_acc:.1%}")

    func_acc = sum(1 for r in results if r["function_match"]) / len(results)
    arg_acc = sum(1 for r in results if r["arg_match"]) / len(results)
    exact = sum(1 for r in results if r["exact_match"]) / len(results)
    avg_time = sum(r["elapsed_s"] for r in results) / len(results)

    print(f"  -> func={func_acc:.1%}  arg={arg_acc:.1%}  exact={exact:.1%}  avg={avg_time:.1f}s")
    return {
        "label": label, "num_cases": len(results),
        "function_accuracy": round(func_acc, 3),
        "argument_accuracy": round(arg_acc, 3),
        "exact_match": round(exact, 3),
        "avg_time_s": round(avg_time, 1),
        "results": results,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--base-only", action="store_true")
    args = parser.parse_args()

    max_cases = 20 if args.quick else None  # None = all cases

    summaries = []

    for cat_name, cat_file in CATEGORIES.items():
        cases = load_bfcl(cat_name)
        if not cases:
            continue

        print(f"\n{'='*55}")
        print(f"  Category: {cat_name} ({len(cases)} cases)")
        print(f"{'='*55}")

        # Base model
        model, tokenizer = load_model(use_adapter=False)
        print(f"\n  [Base Model]")
        s_base = run_eval(model, tokenizer, cases, f"base_{cat_name}", max_cases)
        s_base["category"] = cat_name
        summaries.append(s_base)
        del model; torch.cuda.empty_cache()

        if not args.base_only:
            model_ft, tokenizer_ft = load_model(use_adapter=True)
            print(f"\n  [Fine-tuned]")
            s_ft = run_eval(model_ft, tokenizer_ft, cases, f"ft_{cat_name}", max_cases)
            s_ft["category"] = cat_name
            summaries.append(s_ft)
            del model_ft; torch.cuda.empty_cache()

    # ── Comparison Table ──
    print("\n" + "=" * 70)
    print("  BFCL EVALUATION RESULTS")
    print("=" * 70)
    print(f"  {'Category':<15} {'Base Func':>10} {'Base Arg':>10} {'FT Func':>12} {'FT Arg':>10}")
    print(f"  {'-'*15} {'-'*10} {'-'*10} {'-'*12} {'-'*10}")
    for cat_name in CATEGORIES:
        base_s = [s for s in summaries if s["label"] == f"base_{cat_name}"]
        ft_s = [s for s in summaries if s["label"] == f"ft_{cat_name}"]
        if base_s and ft_s:
            b, f = base_s[0], ft_s[0]
            print(f"  {cat_name:<15} {b['function_accuracy']:>9.1%} {b['argument_accuracy']:>9.1%} "
                  f"{f['function_accuracy']:>11.1%} {f['argument_accuracy']:>9.1%}")
    print("=" * 70)

    # Save
    with open(RESULTS_DIR / "bfcl_eval.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to results/bfcl_eval.json")


if __name__ == "__main__":
    main()
