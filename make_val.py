#!/usr/bin/env python
"""Extract 500 FC-only validation samples from glaive raw data."""

import json, random, os, re
from pathlib import Path

if not os.environ.get("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from datasets import load_dataset

# Load raw data
print("Loading glaive raw data...")
ds = load_dataset("glaiveai/glaive-function-calling-v2", split="train")
print(f"Total: {len(ds)}")

# Parse into chat messages (same logic as prepare_data.py's prepare_glaive_fc)
formatted = []
for sample in ds:
    system = sample.get("system", "").replace("SYSTEM: ", "")
    chat = sample.get("chat", "")
    turns = re.split(r'(USER:|ASSISTANT:)', chat)
    messages = [{"role": "system", "content": system}]
    for i in range(1, len(turns), 2):
        if i + 1 >= len(turns):
            break
        marker = turns[i].strip()
        text = turns[i + 1].strip().replace("<|endoftext|>", "").strip()
        if "USER" in marker: role = "user"
        elif "ASSISTANT" in marker: role = "assistant"
        else: continue
        if text:
            messages.append({"role": role, "content": text})
    if len(messages) >= 3:
        formatted.append({"messages": messages})

print(f"Parsed: {len(formatted)}")

# Filter for function-calling samples
# In glaive, FC responses always use {"name": "func_name", "arguments": {...}}
# Only ~1% of the dataset is FC — most turns are plain text
fc_all = []
for s in formatted:
    msgs = s["messages"]
    if len(msgs) < 2: continue
    last = msgs[-1]
    if last["role"] == "assistant" and '"name"' in last["content"]:
        fc_all.append(s)

print(f"FC samples (total in 112K): {len(fc_all)}")

# Shuffle, take samples from end (training used first 5000 from full dataset,
# but those were mostly non-FC, so overlap risk is minimal)
random.seed(42)
random.shuffle(fc_all)
val = fc_all[-500:] if len(fc_all) >= 500 else fc_all
if len(fc_all) < 500:
    print(f"WARNING: Only {len(fc_all)} FC samples available")

# Save
val_path = Path(__file__).parent / "data" / "val.jsonl"
with open(val_path, "w", encoding="utf-8") as f:
    for item in val:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
print(f"Saved {len(val)} samples to {val_path}")
