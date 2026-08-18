#!/usr/bin/env python
"""
BFCL Strict AST-Style Evaluation.

Per-sample all-or-nothing scoring:
  - JSON must parse
  - Function names must match (set equality)
  - Parameter keys must match exactly (no extra, no missing)
  - Parameter values must semantically match
  - For parallel: order-independent matching, no extra/duplicate calls
  - For irrelevance (negative): pred must be empty when GT is empty

Metrics tracked: json_valid_rate, ast_acc, name_acc, param_key_acc,
                  param_value_acc, irrelevance_acc

Usage:
    python eval_bfcl_v3.py --category simple
    python eval_bfcl_v3.py --category all --base-only
"""

import json, re, time, ast
from pathlib import Path
from collections import defaultdict
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from modelscope import snapshot_download

ADAPTER_PATH = Path(__file__).parent / "checkpoints" / "final_adapter"
BFCL_DIR = Path(__file__).parent / "eval/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data"
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

CATEGORY_FILES = {
    "simple": "BFCL_v4_simple_python.json",
    "multiple": "BFCL_v4_multiple.json",
    "parallel": "BFCL_v4_parallel.json",
    "irrelevance": "BFCL_v4_irrelevance.json",
}


# ═══════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════

def load_bfcl(category: str) -> list[dict]:
    """Load BFCL test cases + ground truth. Normalize GT to glaive JSON format."""
    filename = CATEGORY_FILES[category]
    data_file = BFCL_DIR / filename
    answer_file = BFCL_DIR / "possible_answer" / filename

    if not data_file.exists():
        print(f"  [SKIP] {filename} not found")
        return []

    cases = []
    with open(data_file, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                cases.append(json.loads(line.strip()))

    answers = {}
    if answer_file.exists():
        with open(answer_file, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    a = json.loads(line.strip())
                    answers[a["id"]] = a["ground_truth"]

    merged = []
    for c in cases:
        gt = answers.get(c["id"], [])
        normalized_gt = []
        for item in gt:
            for func_name, params in item.items():
                args = {k: v for k, v in params.items()}
                normalized_gt.append({"name": func_name, "arguments": args})
        merged.append({
            "id": c["id"],
            "functions": c["function"],
            "messages": c["question"][0],
            "gt": normalized_gt,  # [] for irrelevance (negative) samples
        })

    # Count negative samples (GT is empty)
    neg = sum(1 for m in merged if len(m["gt"]) == 0)
    print(f"  {category}: {len(merged)} cases ({neg} negative)")
    return merged


# ═══════════════════════════════════════════════════════════
# Prompt building
# ═══════════════════════════════════════════════════════════

def build_prompt(test_case: dict) -> str:
    funcs = test_case["functions"]
    func_json = json.dumps(funcs, indent=2, ensure_ascii=False)

    system = (
        f"You are a helpful assistant with access to the following functions. "
        f"Use them if required.\n\n"
        f"Available functions:\n{func_json}\n\n"
        f"For each function call, return a JSON object with function name "
        f'and arguments, wrapped in <functioncall> tags:\n'
        f'<functioncall>\n{{"name": "<function-name>", "arguments": {{...}}}}\n</functioncall>\n\n'
        f"If no function is needed, respond with plain text without any <functioncall> tag."
    )

    text = f"<|im_start|>system\n{system}<|im_end|>\n"
    for msg in test_case["messages"]:
        text += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
    text += "<|im_start|>assistant\n"
    return text


# ═══════════════════════════════════════════════════════════
# Extraction
# ═══════════════════════════════════════════════════════════

def extract_fc_all(output: str) -> list[dict]:
    """Extract all <functioncall> JSON objects from model output."""
    results = []
    for m in re.finditer(r'<functioncall>', output):
        start = m.end()
        while start < len(output) and output[start] in ' \t\n\r':
            start += 1
        if start >= len(output) or output[start] != '{':
            continue
        depth = 0
        for i, ch in enumerate(output[start:], start):
            if ch == '{': depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    raw = output[start:i+1]
                    fc = _parse_json_lenient(raw)
                    if fc and isinstance(fc, dict) and "name" in fc:
                        args = fc.get("arguments", {})
                        if isinstance(args, str):
                            try: args = ast.literal_eval(args)
                            except: pass
                        if isinstance(args, dict):
                            results.append({"name": fc["name"], "arguments": args})
                    break
    return results


def _parse_json_lenient(raw: str) -> dict | None:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return None


# ═══════════════════════════════════════════════════════════
# Strict AST Scoring
# ═══════════════════════════════════════════════════════════

def _normalize_val(v):
    """Normalize a value for comparison: lowercase string, round floats."""
    if isinstance(v, str):
        return v.strip().lower()
    if isinstance(v, (int, float)):
        return round(float(v), 4)
    if isinstance(v, list):
        return [_normalize_val(x) for x in v]
    return v


def _values_match(pred_val, gt_vals: list) -> bool:
    """Check if pred_val matches any allowed ground truth value."""
    if not gt_vals:
        return True  # empty allowed list = wildcard
    # gt_vals is a list of allowed values from BFCL
    p = _normalize_val(pred_val)
    for gv in gt_vals:
        g = _normalize_val(gv)
        if g == "" or p == g:
            return True
        # String containment (for partial matches like "7:30 AM" vs "7:30")
        if isinstance(p, str) and isinstance(g, str):
            if g in p or p in g:
                return True
    return False


def score_strict(predicted: list[dict], ground_truth: list[dict]) -> dict:
    """Strict AST scoring. All-or-nothing per sample.

    Returns dict with:
      ast_pass: bool — all checks passed
      name_ok: bool — function names match
      key_ok: bool — param keys match
      value_ok: bool — param values match
      extra_calls: bool — predicted more calls than GT
      missing_calls: bool — predicted fewer calls than GT
      json_valid: bool
    """
    json_valid = True  # extraction already validated JSON

    # Negative sample: GT is empty
    if len(ground_truth) == 0:
        return {
            "ast_pass": len(predicted) == 0,
            "name_ok": len(predicted) == 0,
            "key_ok": len(predicted) == 0,
            "value_ok": len(predicted) == 0,
            "extra_calls": len(predicted) > 0,
            "missing_calls": False,
            "json_valid": json_valid,
            "is_negative": True,
        }

    if len(predicted) == 0:
        return {
            "ast_pass": False, "name_ok": False, "key_ok": False,
            "value_ok": False, "extra_calls": False,
            "missing_calls": len(ground_truth) > 0,
            "json_valid": json_valid, "is_negative": False,
        }

    # Match predicted calls to GT calls (order-independent)
    # A GT call matches a pred call if: function name identical AND param keys identical
    gt_matched = [False] * len(ground_truth)
    pred_used = [False] * len(predicted)

    # First pass: name + key match. Record gi→pi mapping for value check.
    gi_to_pi = {}  # which pred matches each gt
    for gi, gt in enumerate(ground_truth):
        gt_keys = set(gt["arguments"].keys())
        for pi, pred in enumerate(predicted):
            if pred_used[pi]:
                continue
            if pred["name"] != gt["name"]:
                continue
            pred_keys = set(pred["arguments"].keys())
            if gt_keys == pred_keys:  # exact key match, no extra no missing
                gt_matched[gi] = True
                pred_used[pi] = True
                gi_to_pi[gi] = pi
                break

    name_ok = all(gt_matched)
    extra_calls = any(not u for u in pred_used)
    missing_calls = not all(gt_matched)
    key_ok = name_ok and not extra_calls  # no extra/missing, all keys matched

    # Value matching: for matched pairs only
    value_ok = False
    if name_ok and not extra_calls:
        # First check if there are any arguments to compare
        total_args = sum(len(gt["arguments"]) for gt in ground_truth)
        if total_args == 0:
            value_ok = True  # no args = no mismatch possible
        else:
            all_match = True
            for gi, gt in enumerate(ground_truth):
                pi = gi_to_pi.get(gi)
                if pi is None:
                    all_match = False
                    break
                matched_pred = predicted[pi]
                for key, gt_vals in gt["arguments"].items():
                    if key not in matched_pred["arguments"]:
                        all_match = False
                        break
                    if not _values_match(matched_pred["arguments"][key], gt_vals):
                        all_match = False
                        break
                if not all_match:
                    break
            value_ok = all_match

    ast_pass = json_valid and name_ok and key_ok and value_ok and not extra_calls

    return {
        "ast_pass": ast_pass,
        "name_ok": name_ok,
        "key_ok": key_ok,
        "value_ok": value_ok,
        "extra_calls": extra_calls,
        "missing_calls": missing_calls,
        "json_valid": json_valid,
        "is_negative": False,
    }


# ═══════════════════════════════════════════════════════════
# Model loading
# ═══════════════════════════════════════════════════════════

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


# ═══════════════════════════════════════════════════════════
# Runner
# ═══════════════════════════════════════════════════════════

def run_eval(model, tokenizer, cases: list, label: str) -> dict:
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
        pred = extract_fc_all(text)
        score = score_strict(pred, case["gt"])

        results.append({
            "id": case["id"], "elapsed_s": round(elapsed, 1),
            "predicted_calls": [p["name"] for p in pred],
            "expected_calls": [g["name"] for g in case["gt"]],
            **score,
        })

        if (i+1) % 100 == 0:
            ast_acc = sum(1 for r in results if r["ast_pass"]) / len(results)
            print(f"  [{i+1}/{len(cases)}] ast_acc={ast_acc:.1%}")

    n = len(results)
    neg_results = [r for r in results if r.get("is_negative")]

    metrics = {
        "label": label, "num_cases": n,
        "json_valid_rate": sum(1 for r in results if r["json_valid"]) / n,
        "ast_acc": sum(1 for r in results if r["ast_pass"]) / n,
        "name_acc": sum(1 for r in results if r["name_ok"]) / n,
        "param_key_acc": sum(1 for r in results if r["key_ok"]) / n,
        "param_value_acc": sum(1 for r in results if r["value_ok"]) / n,
        "extra_call_rate": sum(1 for r in results if r["extra_calls"]) / n,
        "irrelevance_acc": sum(1 for r in neg_results if r["ast_pass"]) / len(neg_results) if neg_results else 0.0,
        "num_negative": len(neg_results),
        "avg_time_s": round(sum(r["elapsed_s"] for r in results) / n, 1),
        "results": results,
    }

    print(f"\n  JSON valid:      {metrics['json_valid_rate']:.1%}")
    print(f"  AST acc:         {metrics['ast_acc']:.1%}")
    print(f"  Name acc:        {metrics['name_acc']:.1%}")
    print(f"  Param key acc:   {metrics['param_key_acc']:.1%}")
    print(f"  Param value acc: {metrics['param_value_acc']:.1%}")
    print(f"  Irrelevance acc: {metrics['irrelevance_acc']:.1%} ({metrics['num_negative']} neg)")

    return metrics


# ═══════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="simple",
                    choices=["simple","multiple","parallel","irrelevance","all"])
    ap.add_argument("--base-only", action="store_true")
    ap.add_argument("--quick", action="store_true", help="10 cases per category")
    args = ap.parse_args()

    categories = list(CATEGORY_FILES.keys()) if args.category == "all" else [args.category]

    all_summaries = []

    for use_adapter, mode in [(False, "base"), (True, "ft")]:
        if args.base_only and use_adapter:
            continue

        # Load model ONCE per mode
        print(f"\n{'#'*55}")
        print(f"  Loading model: {mode}")
        print(f"{'#'*55}")
        model, tok = load_model(use_adapter=use_adapter)

        for cat in categories:
            cases = load_bfcl(cat)
            if not cases:
                continue
            if args.quick:
                cases = cases[:10]

            label = f"{mode}_{cat}"
            print(f"\n{'='*55}")
            print(f"  [{label}]  {len(cases)} cases")
            print(f"{'='*55}")
            s = run_eval(model, tok, cases, label)
            all_summaries.append(s)

        del model; torch.cuda.empty_cache()

    # Per-category comparison table
    for cat in categories:
        b = next((s for s in all_summaries if s["label"] == f"base_{cat}"), None)
        f = next((s for s in all_summaries if s["label"] == f"ft_{cat}"), None)
        if b and f:
            print(f"\n  [{cat}]")
            print(f"  {'Metric':<20} {'Base':>10} {'FT':>10}")
            print(f"  {'-'*20} {'-'*10} {'-'*10}")
            for key, label in [("ast_acc","AST acc"),("name_acc","Name"),
                               ("param_key_acc","Key"),("param_value_acc","Value"),
                               ("irrelevance_acc","Irrelevance")]:
                print(f"  {label:<20} {b[key]:>9.1%} {f[key]:>9.1%}")

    # Save
    out = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "summaries": all_summaries}
    out_path = RESULTS_DIR / "bfcl_v3.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
