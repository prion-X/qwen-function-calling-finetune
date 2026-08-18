#!/usr/bin/env python
"""
Cross-distribution evaluation: fine-tuned model on BFCL test cases.

- Model trained on glaive format (<functioncall> + JSON)
- Evaluated on BFCL questions (different function names, different domain)
- Ground truth extracted from BFCL possible_answer into glaive JSON format

This tests REAL generalization — not same-distribution memorization.

Usage:
    python eval_bfcl_v2.py                     # all BFCL simple cases
    python eval_bfcl_v2.py --category multiple  # BFCL multiple category
"""

import json, re, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from modelscope import snapshot_download

ADAPTER_PATH = Path(__file__).parent / "checkpoints" / "final_adapter"
BFCL_DIR = Path(__file__).parent / "eval/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data"
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ───────────────────────────────────────────────────────────
# BFCL data loading
# ───────────────────────────────────────────────────────────

def load_bfcl(category: str = "simple") -> list[dict]:
    """Load BFCL test cases with ground truth. Returns list of {id, functions, messages, gt_func_name, gt_args}."""
    # simple has _python suffix; others don't
    if category == "simple":
        data_file = BFCL_DIR / "BFCL_v4_simple_python.json"
        answer_file = BFCL_DIR / "possible_answer" / "BFCL_v4_simple_python.json"
    else:
        data_file = BFCL_DIR / f"BFCL_v4_{category}.json"
        answer_file = BFCL_DIR / "possible_answer" / f"BFCL_v4_{category}.json"

    if not data_file.exists():
        print(f"BFCL data not found: {data_file}")
        return []

    # Load test cases
    cases = []
    with open(data_file, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                cases.append(json.loads(line.strip()))

    # Load answers
    answers = {}
    if answer_file.exists():
        with open(answer_file, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    a = json.loads(line.strip())
                    answers[a["id"]] = a["ground_truth"]

    # Merge and normalize ground truth into glaive JSON format
    merged = []
    for c in cases:
        gt = answers.get(c["id"], [])
        # BFCL ground truth: [{"func_name": {"param": [allowed_values]}}]
        # Normalize to: {"name": "func_name", "arguments": {"param": value}}
        normalized_gt = []
        for item in gt:
            for func_name, params in item.items():
                args = {k: v[0] for k, v in params.items() if v}
                normalized_gt.append({"name": func_name, "arguments": args})

        merged.append({
            "id": c["id"],
            "functions": c["function"],       # available function definitions
            "messages": c["question"][0],      # user/assistant turns
            "gt": normalized_gt,               # expected function calls (glaive format)
        })

    return merged


# ───────────────────────────────────────────────────────────
# Prompt building
# ───────────────────────────────────────────────────────────

def build_prompt(test_case: dict) -> str:
    """Build Qwen chat-format prompt with BFCL function definitions.

    We use the glaive-style system prompt with <functioncall> format,
    because that's what the model was trained on.
    """
    funcs = test_case["functions"]
    func_json = json.dumps(funcs, indent=2, ensure_ascii=False)

    system = (
        f"You are a helpful assistant with access to the following functions. "
        f"Use them if required.\n\n"
        f"Available functions:\n{func_json}\n\n"
        f"For each function call, return a JSON object with function name "
        f'and arguments, wrapped in <functioncall> tags:\n'
        f'<functioncall>\n{{"name": "<function-name>", "arguments": {{...}}}}\n</functioncall>'
    )

    text = f"<|im_start|>system\n{system}<|im_end|>\n"
    for msg in test_case["messages"]:
        text += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
    text += "<|im_start|>assistant\n"
    return text


# ───────────────────────────────────────────────────────────
# Extraction & Scoring
# ───────────────────────────────────────────────────────────

def extract_fc(output: str) -> list[dict]:
    """Extract all function calls from model output (glaive format)."""
    results = []
    # Format: <functioncall> {"name": "...", "arguments": {...}}
    # Use balanced-brace matching because arguments may contain nested JSON
    for m in re.finditer(r'<functioncall>', output):
        start = m.end()
        # Skip whitespace/newlines between <functioncall> and the JSON
        while start < len(output) and output[start] in ' \t\n\r':
            start += 1
        if start >= len(output) or output[start] != '{': continue
        depth = 0
        for i, ch in enumerate(output[start:], start):
            if ch == '{': depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    raw = output[start:i+1]
                    try:
                        fc = json.loads(raw)
                    except json.JSONDecodeError:
                        import ast
                        try: fc = ast.literal_eval(raw)
                        except: fc = None
                    if fc and isinstance(fc, dict) and "name" in fc:
                        args = fc.get("arguments", {})
                        if isinstance(args, str):
                            try: args = ast.literal_eval(args)
                            except: pass
                        results.append({"name": fc["name"], "arguments": args})
                    break
    return results


def score_fc(predicted: list[dict], ground_truth: list[dict]) -> dict:
    """Score predicted function calls against BFCL ground truth.

    Metrics:
      - func_acc: predicted function names == expected function names
      - arg_f1: precision/recall of argument key correctness
    """
    if not predicted or not ground_truth:
        return {"func_correct": False, "arg_score": 0.0}

    pred_names = set(p["name"] for p in predicted)
    gt_names = set(g["name"] for g in ground_truth)
    func_correct = pred_names == gt_names

    # Argument scoring: for each expected function, check argument overlap
    arg_scores = []
    for gt_item in ground_truth:
        gt_name = gt_item["name"]
        gt_args = gt_item.get("arguments", {})
        if isinstance(gt_args, str):
            import ast
            try: gt_args = ast.literal_eval(gt_args)
            except: gt_args = {}

        # Find matching prediction
        match = next((p for p in predicted if p["name"] == gt_name), None)
        if match is None:
            arg_scores.append(0.0)
            continue

        pred_args = match.get("arguments", {})
        if isinstance(pred_args, str):
            import ast
            try: pred_args = ast.literal_eval(pred_args)
            except: pred_args = {}

        if not gt_args:
            arg_scores.append(1.0)
            continue

        # How many expected keys are in predicted args?
        gt_keys = set(gt_args.keys())
        pred_keys = set(pred_args.keys())
        precision = len(gt_keys & pred_keys) / len(pred_keys) if pred_keys else 0.0
        recall = len(gt_keys & pred_keys) / len(gt_keys) if gt_keys else 1.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        arg_scores.append(f1)

    avg_arg = sum(arg_scores) / len(arg_scores) if arg_scores else 0.0

    return {
        "func_correct": func_correct,
        "arg_score": round(avg_arg, 3),
        "predicted_funcs": list(pred_names),
        "expected_funcs": list(gt_names),
    }


# ───────────────────────────────────────────────────────────
# Model loading
# ───────────────────────────────────────────────────────────

def load_model(use_adapter: bool = True):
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


# ───────────────────────────────────────────────────────────
# Runner
# ───────────────────────────────────────────────────────────

def run_bfcl(model, tokenizer, cases: list, label: str) -> dict:
    results = []
    for i, case in enumerate(cases):
        prompt = build_prompt(case)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                           max_length=2048).to(model.device)
        ilen = inputs.input_ids.shape[1]
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=200, temperature=0,
                                  do_sample=False, pad_token_id=tokenizer.pad_token_id)
        elapsed = time.perf_counter() - t0
        text = tokenizer.decode(out[0][ilen:], skip_special_tokens=True)
        pred = extract_fc(text)
        score = score_fc(pred, case["gt"])

        results.append({
            "id": case["id"], "elapsed_s": round(elapsed, 1),
            "predicted": pred, "ground_truth": case["gt"],
            **score,
        })

        if (i+1) % 50 == 0:
            acc = sum(1 for r in results if r["func_correct"]) / len(results)
            print(f"  [{i+1}/{len(cases)}] func_acc={acc:.1%}")

    func_acc = sum(1 for r in results if r["func_correct"]) / len(results)
    arg_score = sum(r["arg_score"] for r in results) / len(results)
    print(f"  -> func={func_acc:.1%}  arg={arg_score:.3f}")

    return {
        "label": label, "num_cases": len(results),
        "function_accuracy": round(func_acc, 3),
        "argument_score": round(arg_score, 3),
        "results": results,
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="simple", choices=["simple","multiple","parallel"])
    ap.add_argument("--base-only", action="store_true")
    ap.add_argument("--quick", action="store_true", help="10 cases only")
    args = ap.parse_args()

    cases = load_bfcl(args.category)
    if args.quick:
        cases = cases[:10]
    print(f"\nBFCL {args.category}: {len(cases)} cases\n")

    summaries = []

    for use_adapter, label in [(False, f"base_{args.category}"),
                                (True, f"ft_{args.category}")]:
        if args.base_only and use_adapter: continue
        print(f"[{label}]")
        model, tok = load_model(use_adapter=use_adapter)
        s = run_bfcl(model, tok, cases, label)
        summaries.append(s)
        del model; torch.cuda.empty_cache()

    if len(summaries) == 2:
        b, f = summaries
        print(f"\n{'='*50}")
        print(f"  BFCL {args.category} — Cross-Distribution Evaluation")
        print(f"  {'':<15} {'Base':>15} {'Fine-tuned':>15}")
        print(f"  {'Func accuracy':<15} {b['function_accuracy']:>14.1%} "
              f"{f['function_accuracy']:>14.1%}")
        print(f"  {'Arg score':<15} {b['argument_score']:>14.3f} "
              f"{f['argument_score']:>14.3f}")
        print(f"{'='*50}")

    out_path = RESULTS_DIR / f"bfcl_v2_{args.category}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
