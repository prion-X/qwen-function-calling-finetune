#!/usr/bin/env python
"""
Prepare glaive function-calling training data — standard multi-turn parsing.

Each multi-turn conversation is split into individual training samples,
one per assistant turn. Both FC and non-FC turns are included to teach
the model when to call functions AND when to respond with plain text.

Output: train.jsonl (~5000), val.jsonl (~500)
"""

import json, random, re, os
from pathlib import Path

if not os.environ.get("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from datasets import load_dataset

OUT_DIR = Path(__file__).parent / "data"
OUT_DIR.mkdir(exist_ok=True)


def parse_glaive_multi_turn(ds) -> list[dict]:
    """Parse glaive multi-turn conversations into per-turn training samples.

    For each multi-turn conversation, extract every assistant response
    (both FC and non-FC) paired with its preceding conversation history.

    Returns list of {messages: [{role, content}, ...]}
    """
    samples = []
    for item in ds:
        system_text = item.get("system", "").replace("SYSTEM: ", "")
        chat = item.get("chat", "")

        # Split into turns
        turns = re.split(r'(USER:|ASSISTANT:|FUNCTION RESPONSE:)', chat)
        # Build conversation history incrementally
        messages = [{"role": "system", "content": system_text}]

        for i in range(1, len(turns), 2):
            if i + 1 >= len(turns):
                break
            marker = turns[i].strip()
            text = turns[i+1].strip().replace("<|endoftext|>", "").strip()

            if marker == "USER:":
                if text:
                    messages.append({"role": "user", "content": text})
            elif marker == "ASSISTANT:":
                if text:
                    messages.append({"role": "assistant", "content": text})
                    # Every assistant turn becomes a training sample
                    # The model learns to predict THIS response given the history
                    samples.append({"messages": list(messages)})
            # FUNCTION RESPONSE: skip — tool output, not model speech

    return samples


def main():
    print("Loading glaiveai/glaive-function-calling-v2...")
    ds = load_dataset("glaiveai/glaive-function-calling-v2", split="train")
    print(f"  Total conversations: {len(ds)}")

    samples = parse_glaive_multi_turn(ds)
    print(f"  Total training samples (all turns): {len(samples)}")

    # Stats
    fc_turns = sum(1 for s in samples
                   if "<functioncall>" in s["messages"][-1]["content"])
    print(f"  FC turns: {fc_turns} ({fc_turns/len(samples):.0%})")
    print(f"  Non-FC turns: {len(samples)-fc_turns}")

    # Shuffle and split
    random.seed(42)
    random.shuffle(samples)
    train = samples[:10000]
    val = samples[10000:11000]

    for name, data in [("train", train), ("val", val)]:
        path = OUT_DIR / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        fc = sum(1 for s in data if "<functioncall>" in s["messages"][-1]["content"])
        print(f"  {path}: {len(data)} samples ({fc} FC)")

    print("Done.")


if __name__ == "__main__":
    main()
