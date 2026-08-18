#!/usr/bin/env python
"""
Balanced FC training data from two sources:

  glaive (112K)  → simple + irrelevance (natural mix of FC + rejection)
  xLAM-60K       → multiple + parallel (structured function call samples)

Target distribution (~10K total):
  simple:      4000 (glaive)
  multiple:    2000 (xLAM + glaive)
  parallel:    2000 (xLAM only — glaive has almost none)
  irrelevance: 2000 (glaive non-FC turns)
"""

import json, random, re, os
from pathlib import Path
from collections import Counter

if not os.environ.get("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from datasets import load_dataset

OUT_DIR = Path(__file__).parent / "data"
OUT_DIR.mkdir(exist_ok=True)


# ═══════════════════════════════════════════════════════
# BFCL-aligned system prompt — IDENTICAL to eval_bfcl_v3.build_prompt
# ═══════════════════════════════════════════════════════

def build_bfcl_system_prompt(tools: list) -> str:
    """Build system prompt in the EXACT same format as BFCL evaluation."""
    func_json = json.dumps(tools, indent=2, ensure_ascii=False)
    return (
        f"You are a helpful assistant with access to the following functions. "
        f"Use them if required.\n\n"
        f"Available functions:\n{func_json}\n\n"
        f"For each function call, return a JSON object with function name "
        f'and arguments, wrapped in <functioncall> tags:\n'
        f'<functioncall>\n{{"name": "<function-name>", "arguments": {{...}}}}\n</functioncall>\n\n'
        f"If no function is needed, respond with plain text without any <functioncall> tag."
    )


def normalize_tool_bfcl(tool: dict) -> dict:
    """Normalize a function definition to BFCL schema style.

    BFCL style: {name, description, parameters: {type: "dict", properties: {...}, required: [...]}}
    """
    params = tool.get("parameters", {})
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except json.JSONDecodeError:
            params = {}

    # If params is flat (xLAM style): {"type": {"description": ..., "type": "str"}}
    # Convert to BFCL: properties = flat dict, type = "dict"
    if "properties" not in params:
        properties = {}
        required = []
        for pname, pdef in params.items():
            if isinstance(pdef, dict):
                prop = {
                    "type": pdef.get("type", "string"),
                    "description": pdef.get("description", ""),
                }
                properties[pname] = prop
                if "default" not in pdef and pdef.get("type") != "NoneType":
                    required.append(pname)
        params = {
            "type": "dict",
            "properties": properties,
            "required": required,
        }
    elif params.get("type") in ("object", None):
        params = {**params, "type": "dict"}

    return {
        "name": tool["name"],
        "description": tool.get("description", ""),
        "parameters": params,
    }


# ═══════════════════════════════════════════════════════
# Glaive — single-turn parser
# ═══════════════════════════════════════════════════════

def parse_glaive(ds) -> list[dict]:
    """Extract all assistant turns from glaive multi-turn dialogues.

    System prompt is REBUILT in BFCL-aligned format.
    Function definitions are normalized to BFCL schema style.
    """
    samples = []
    for item in ds:
        system_text = item.get("system", "").replace("SYSTEM: ", "")
        chat = item.get("chat", "")

        # Extract tool definitions from original glaive system prompt
        tools = []
        # glaive system contains JSON function defs — try to parse
        try:
            m = re.search(r'\[.*\]', system_text, re.DOTALL)
            if m:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, list):
                    tools = parsed
        except json.JSONDecodeError:
            tools = []

        # Rebuild system prompt in BFCL format (if tools found)
        if tools:
            normalized = [normalize_tool_bfcl(t) for t in tools if isinstance(t, dict)]
            new_system = build_bfcl_system_prompt(normalized)
        else:
            new_system = system_text  # fallback: keep original

        turns = re.split(r'(USER:|ASSISTANT:|FUNCTION RESPONSE:)', chat)
        messages = [{"role": "system", "content": new_system}]
        for i in range(1, len(turns), 2):
            if i + 1 >= len(turns): break
            marker = turns[i].strip()
            text = turns[i+1].strip().replace("<|endoftext|>", "").strip()
            if marker == "USER:" and text:
                messages.append({"role": "user", "content": text})
            elif marker == "ASSISTANT:" and text:
                messages.append({"role": "assistant", "content": text})
                samples.append({"messages": list(messages)})
    return samples


def classify_glaive(samples: list) -> dict:
    """Classify glaive samples by task type."""
    simple, irrelevance = [], []
    for s in samples:
        last = s["messages"][-1]
        if last["role"] != "assistant":
            continue
        if "<functioncall>" in last["content"]:
            simple.append(s)
        else:
            irrelevance.append(s)
    return simple, irrelevance


# ═══════════════════════════════════════════════════════
# xLAM-60K — structured function calling dataset
# ═══════════════════════════════════════════════════════

def parse_xlam(filepath: str) -> dict:
    """Parse xLAM-60K JSON into glaive-style messages.

    xLAM format:
      query: user question
      answers: JSON string of function call(s) [{name, arguments}, ...]
      tools: JSON string of function definitions

    Classify: len(calls)==1 → multiple; len(calls)>1 → parallel.
    """
    with open(filepath, encoding="utf-8") as f:
        raw_data = json.load(f)

    multiple, parallel_h = [], []
    for item in raw_data:
        try:
            answers = json.loads(item["answers"])
            tools = json.loads(item["tools"])
        except (json.JSONDecodeError, KeyError):
            continue

        # Build system prompt with tools (BFCL-aligned)
        normalized_tools = [normalize_tool_bfcl(t) for t in tools if isinstance(t, dict)]
        system = build_bfcl_system_prompt(normalized_tools)

        # Build assistant response with <functioncall> tags (glaive style)
        assistant_text = ""
        for call in answers:
            assistant_text += (
                f'<functioncall>\n{json.dumps(call, ensure_ascii=False)}\n</functioncall>\n'
            )

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": item["query"]},
            {"role": "assistant", "content": assistant_text.strip()},
        ]

        if len(answers) > 1:
            parallel_h.append({"messages": messages})
        elif len(answers) == 1:
            multiple.append({"messages": messages})

    return multiple, parallel_h


# ═══════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════

def main():
    random.seed(42)

    # ── Glaive ──
    print("Loading glaive...")
    ds_glaive = load_dataset("glaiveai/glaive-function-calling-v2", split="train")
    glaive_all = parse_glaive(ds_glaive)
    glaive_fc, glaive_text = classify_glaive(glaive_all)
    print(f"  glaive FC: {len(glaive_fc)}  Irrelevance: {len(glaive_text)}")
    # Deduplicate FC by function name to reduce domain skew (lyrics 50%+)
    seen_funcs = set()
    glaive_fc_dedup = []
    for s in glaive_fc:
        m = re.search(r'"name":\s*"(\w+)"', s["messages"][-1]["content"])
        fn = m.group(1) if m else hash(s["messages"][-1]["content"])
        if fn not in seen_funcs or len(seen_funcs) < 500:
            seen_funcs.add(fn)
            glaive_fc_dedup.append(s)
    random.shuffle(glaive_fc_dedup)
    random.shuffle(glaive_text)
    print(f"  glaive FC dedup: {len(glaive_fc_dedup)}  ({len(seen_funcs)} unique functions)")

    # ── xLAM ──
    print("Loading xLAM-60K from local...")
    xlam_json = OUT_DIR / "xlam-function-calling-60k" / "xlam_function_calling_60k.json"
    if xlam_json.exists():
        xlam_multi, xlam_parallel = parse_xlam(str(xlam_json))
        print(f"  xLAM multiple: {len(xlam_multi)}  parallel: {len(xlam_parallel)}")
    else:
        print(f"  xLAM not found at {xlam_json}, skipping")
        xlam_multi, xlam_parallel = [], []

    # ── Assemble balanced dataset ──
    N = 2500  # per category target

    train_parts = {
        "simple": glaive_fc_dedup[:N],
        "multiple": xlam_multi[:N] if xlam_multi else [],
        "parallel": xlam_parallel[:N] if xlam_parallel else [],
        "irrelevance": glaive_text[:N],
    }

    # Print distribution
    print(f"\n  Training composition:")
    all_train = []
    for cat, data in train_parts.items():
        print(f"    {cat}: {len(data)}")
        all_train.extend(data)
    random.shuffle(all_train)
    print(f"    Total: {len(all_train)}")

    # Split train/val
    split = int(len(all_train) * 0.9)
    train = all_train[:split]
    val = all_train[split:]

    for name, data in [("train", train), ("val", val)]:
        path = OUT_DIR / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        cnt = Counter()
        for s in data:
            last = s["messages"][-1]
            if "<functioncall>" in last["content"]:
                cnt["FC"] += 1
            else:
                cnt["text"] += 1
        print(f"    {path}: {len(data)} samples ({dict(cnt)})")

    print("Done.")


if __name__ == "__main__":
    main()
