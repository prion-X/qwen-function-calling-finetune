#!/usr/bin/env python
"""
Function Calling Evaluation: base model vs fine-tuned adapter.

Uses a subset of BFCL-style test cases to measure:
  1. Function name accuracy: does model pick the right function?
  2. Argument accuracy: are the arguments correct?

Usage:
    python eval_fc.py                          # full eval
    python eval_fc.py --quick                   # 10-sample sanity check
    python eval_fc.py --base_only               # evaluate base model only
"""

import json, re, time, os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from modelscope import snapshot_download

# ── Config ──────────────────────────────────────────────
ADAPTER_PATH = Path(__file__).parent / "checkpoints" / "final_adapter"
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ── Test Cases ──────────────────────────────────────────
# Each case: system prompt with function defs, user query, expected function name + args
BFCL_SAMPLES = [
    {
        "id": "fc_001",
        "functions": [
            {"name": "get_weather", "description": "Get current weather for a city",
             "parameters": {"city": "string", "units": "string"}}
        ],
        "user": "What's the weather like in Tokyo? Use Celsius.",
        "expected_function": "get_weather",
        "expected_args": {"city": "Tokyo", "units": "celsius"},
        "loose_args": ["tokyo", "Tokyo"],  # looser check for arg value
    },
    {
        "id": "fc_002",
        "functions": [
            {"name": "search_flights", "description": "Search for flights",
             "parameters": {"from": "string", "to": "string", "date": "string"}}
        ],
        "user": "Find me a flight from Beijing to Shanghai on August 20th.",
        "expected_function": "search_flights",
        "expected_args": {"from": "Beijing", "to": "Shanghai", "date": "August 20"},
        "loose_args": ["beijing", "shanghai"],
    },
    {
        "id": "fc_003",
        "functions": [
            {"name": "calculate", "description": "Evaluate a mathematical expression",
             "parameters": {"expression": "string"}},
            {"name": "convert_currency", "description": "Convert between currencies",
             "parameters": {"amount": "number", "from": "string", "to": "string"}}
        ],
        "user": "How much is 100 USD in Japanese Yen?",
        "expected_function": "convert_currency",
        "expected_args": {"amount": 100.0, "from": "USD", "to": "JPY"},
        "loose_args": ["usd", "jpy", "yen"],
    },
    {
        "id": "fc_004",
        "functions": [
            {"name": "send_email", "description": "Send an email",
             "parameters": {"to": "string", "subject": "string", "body": "string"}},
            {"name": "search_contacts", "description": "Search address book",
             "parameters": {"query": "string"}}
        ],
        "user": "Email John about the project deadline extension.",
        "expected_function": "send_email",
        "expected_args": {"to": "John", "subject": "Project deadline extension"},
        "loose_args": ["john", "deadline", "extension"],
    },
    {
        "id": "fc_005",
        "functions": [
            {"name": "get_stock_price", "description": "Get current stock price",
             "parameters": {"symbol": "string"}},
            {"name": "get_company_info", "description": "Get company information",
             "parameters": {"company": "string"}}
        ],
        "user": "What's Apple's stock price?",
        "expected_function": "get_stock_price",
        "expected_args": {"symbol": "AAPL"},
        "loose_args": ["aapl", "apple"],
    },
    {
        "id": "fc_006",
        "functions": [
            {"name": "set_timer", "description": "Set a countdown timer",
             "parameters": {"duration_seconds": "integer"}},
            {"name": "set_alarm", "description": "Set an alarm for a specific time",
             "parameters": {"time": "string"}}
        ],
        "user": "Wake me up at 7:30 AM tomorrow.",
        "expected_function": "set_alarm",
        "expected_args": {"time": "7:30 AM"},
        "loose_args": ["7:30", "07:30"],
    },
    {
        "id": "fc_007",
        "functions": [
            {"name": "play_music", "description": "Play music from a playlist or artist",
             "parameters": {"query": "string"}},
            {"name": "get_lyrics", "description": "Get lyrics for a song",
             "parameters": {"song": "string", "artist": "string"}}
        ],
        "user": "Play some Taylor Swift songs.",
        "expected_function": "play_music",
        "expected_args": {"query": "Taylor Swift"},
        "loose_args": ["taylor", "swift"],
    },
    {
        "id": "fc_008",
        "functions": [
            {"name": "translate", "description": "Translate text between languages",
             "parameters": {"text": "string", "target_language": "string"}},
            {"name": "detect_language", "description": "Detect the language of a text",
             "parameters": {"text": "string"}}
        ],
        "user": "How do you say 'good morning' in French?",
        "expected_function": "translate",
        "expected_args": {"text": "good morning", "target_language": "French"},
        "loose_args": ["french", "morning", "good"],
    },
    {
        "id": "fc_009",
        "functions": [
            {"name": "create_reminder", "description": "Create a reminder",
             "parameters": {"text": "string", "datetime": "string"}},
            {"name": "list_reminders", "description": "List all reminders",
             "parameters": {}}
        ],
        "user": "Remind me to submit the report by Friday 5pm.",
        "expected_function": "create_reminder",
        "expected_args": {"text": "Submit the report", "datetime": "Friday 5pm"},
        "loose_args": ["report", "friday", "submit"],
    },
    {
        "id": "fc_010",
        "functions": [
            {"name": "book_restaurant", "description": "Make a restaurant reservation",
             "parameters": {"restaurant": "string", "date": "string", "time": "string", "party_size": "integer"}},
            {"name": "get_restaurant_info", "description": "Get restaurant details and reviews",
             "parameters": {"restaurant": "string"}}
        ],
        "user": "Book a table for 4 at Din Tai Fung this Saturday at 7pm.",
        "expected_function": "book_restaurant",
        "expected_args": {"restaurant": "Din Tai Fung", "party_size": 4, "date": "Saturday", "time": "7pm"},
        "loose_args": ["din", "tai", "fung", "saturday"],
    },
]


def build_prompt(functions: list, user_query: str) -> str:
    """Build a function-calling prompt with function definitions."""
    func_defs = json.dumps([{
        "name": f["name"],
        "description": f["description"],
        "parameters": f["parameters"],
    } for f in functions], indent=2)

    return (
        f"You are a helpful assistant with access to the following functions. "
        f"Use them if required.\n\n{func_defs}\n\n"
        f"User query: {user_query}\n\n"
        f"Respond with a JSON object containing 'name' (function name) and 'arguments' (parameter values). "
        f"If no function is needed, respond with 'name': null. "
        f"Output ONLY the JSON, nothing else.\n\n"
        f"Assistant:"
    )


def extract_fc_json(output: str) -> dict | None:
    """Extract function call JSON from model output."""
    # Try ```json block first
    m = re.search(r'```(?:json)?\s*(.*?)```', output, re.DOTALL)
    text = m.group(1).strip() if m else output.strip()

    # Find JSON object
    m = re.search(r'\{.*\}', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return None


def score_single(fc_json: dict, expected: dict) -> dict:
    """Score a single function call against expected."""
    func_correct = fc_json.get("name") == expected["expected_function"]
    args = fc_json.get("arguments", {})
    expected_args = expected["expected_args"]
    loose = [a.lower() for a in expected.get("loose_args", [])]

    # Argument scoring: check if values appear in the JSON (loose)
    args_text = json.dumps(args).lower()
    arg_hits = sum(1 for a in loose if a.lower() in args_text)
    arg_score = arg_hits / len(loose) if loose else 1.0

    return {
        "function_correct": func_correct,
        "arg_score": round(arg_score, 2),
        "expected_function": expected["expected_function"],
        "got_function": fc_json.get("name"),
        "expected_args": expected_args,
        "got_args": args,
    }


def load_model(use_adapter: bool = True):
    """Load base model + optionally attach LoRA adapter."""
    ms_id = "qwen/Qwen2.5-7B-Instruct"
    model_path = snapshot_download(ms_id)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if use_adapter and ADAPTER_PATH.exists():
        # Load in 4-bit (same as training) for adapter compatibility
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        print(f"Loading adapter from {ADAPTER_PATH}")
        model = PeftModel.from_pretrained(model, str(ADAPTER_PATH))
        # Do NOT merge — QLoRA adapters must stay as LoRA layers
        # on the 4-bit base model for correct inference

    model.eval()
    return model, tokenizer


def run_eval(model, tokenizer, samples: list, label: str) -> dict:
    """Run function calling evaluation on a list of test samples."""
    results = []
    for sample in samples:
        prompt = build_prompt(sample["functions"], sample["user"])
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        input_len = inputs.input_ids.shape[1]

        t0 = time.perf_counter()
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=200, temperature=0,
                                     do_sample=False, pad_token_id=tokenizer.pad_token_id)
        elapsed = time.perf_counter() - t0

        output_text = tokenizer.decode(output[0][input_len:], skip_special_tokens=True)
        fc_json = extract_fc_json(output_text)

        if fc_json:
            score = score_single(fc_json, sample)
        else:
            score = {"function_correct": False, "arg_score": 0.0,
                     "expected_function": sample["expected_function"],
                     "got_function": None, "got_args": {},
                     "parse_error": output_text[:100]}

        score["id"] = sample["id"]
        score["elapsed_s"] = round(elapsed, 1)
        results.append(score)

        icon = "✅" if score["function_correct"] else "❌"
        print(f"  {icon} {sample['id']}: {score.get('got_function','?')} "
              f"(arg={score['arg_score']:.1f}) {elapsed:.1f}s")

    # Aggregate
    func_acc = sum(1 for r in results if r["function_correct"]) / len(results)
    avg_arg = sum(r["arg_score"] for r in results) / len(results)
    avg_time = sum(r["elapsed_s"] for r in results) / len(results)

    summary = {
        "label": label,
        "num_samples": len(results),
        "function_accuracy": round(func_acc, 3),
        "avg_arg_score": round(avg_arg, 3),
        "avg_time_s": round(avg_time, 1),
        "results": results,
    }

    print(f"\n  Function accuracy: {func_acc:.1%}  Arg score: {avg_arg:.2f}  "
          f"Avg: {avg_time:.1f}s")
    return summary


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="3-sample test")
    parser.add_argument("--base_only", action="store_true", help="Only evaluate base model")
    args = parser.parse_args()

    samples = BFCL_SAMPLES[:3] if args.quick else BFCL_SAMPLES

    summaries = []

    # ── Base model (no fine-tuning) ──
    model, tokenizer = load_model(use_adapter=False)
    print("\n== Base Model (Qwen2.5-7B) ==\n")
    s_base = run_eval(model, tokenizer, samples, "base")
    summaries.append(s_base)
    del model; torch.cuda.empty_cache()

    if not args.base_only:
        # ── Fine-tuned model ──
        model_ft, tokenizer_ft = load_model(use_adapter=True)
        print("\n== Fine-tuned Model (QLoRA) ==\n")
        s_ft = run_eval(model_ft, tokenizer_ft, samples, "fine-tuned")
        summaries.append(s_ft)
        del model_ft; torch.cuda.empty_cache()

    # ── Print comparison ──
    if len(summaries) == 2:
        s_base, s_ft = summaries
        print("\n" + "=" * 55)
        print("  FUNCTION CALLING EVALUATION")
        print("=" * 55)
        print(f"  {'':<20} {'Base':>15} {'Fine-tuned':>15}")
        print(f"  {'':<20} {'-'*15} {'-'*15}")
        print(f"  {'Function accuracy':<20} {s_base['function_accuracy']:>14.1%} "
              f"{s_ft['function_accuracy']:>14.1%}")
        print(f"  {'Argument score':<20} {s_base['avg_arg_score']:>14.2f} "
              f"{s_ft['avg_arg_score']:>14.2f}")
        print(f"  {'Avg time':<20} {s_base['avg_time_s']:>14.1f}s "
              f"{s_ft['avg_time_s']:>14.1f}s")
        delta_func = s_ft["function_accuracy"] - s_base["function_accuracy"]
        delta_arg = s_ft["avg_arg_score"] - s_base["avg_arg_score"]
        print(f"\n  Improvement: +{delta_func:.1%} func acc, +{delta_arg:.2f} arg score")
        print("=" * 55)

    # Save
    out_path = RESULTS_DIR / "fc_eval.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
