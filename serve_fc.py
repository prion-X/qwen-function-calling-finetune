#!/usr/bin/env python
"""
OpenAI-compatible server for fine-tuned function-calling model.

Usage:
    python serve_fc.py              # fine-tuned model
    python serve_fc.py --base       # base model (for comparison)
"""

import sys, json, time, argparse
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from modelscope import snapshot_download
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

ADAPTER_PATH = Path(__file__).parent / "checkpoints" / "final_adapter"

# ── FastAPI ──────────────────────────────
app = FastAPI(title="Function Calling Model Server")
model = None
tokenizer = None


class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: list[Message]
    max_tokens: int = 256
    temperature: float = 0.0

class ChatResponse(BaseModel):
    choices: list


@app.post("/v1/chat/completions")
async def chat(req: ChatRequest):
    global model, tokenizer

    # Build Qwen chat format from messages
    text = ""
    for msg in req.messages:
        role = msg.role
        content = msg.content
        if role == "system":
            text += f"<|im_start|>system\n{content}<|im_end|>\n"
        elif role == "user":
            text += f"<|im_start|>user\n{content}<|im_end|>\n"
        elif role == "assistant":
            text += f"<|im_start|>assistant\n{content}<|im_end|>\n"
    text += "<|im_start|>assistant\n"

    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    input_len = inputs.input_ids.shape[1]

    t0 = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=req.max_tokens,
                                     temperature=req.temperature,
                                     do_sample=(req.temperature > 0),
                                     pad_token_id=tokenizer.pad_token_id)
    elapsed = time.perf_counter() - t0

    output_text = tokenizer.decode(output_ids[0][input_len:], skip_special_tokens=True)
    prompt_tokens = input_len
    completion_tokens = output_ids.shape[1] - input_len

    return {
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": output_text},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "timings": {
            "total_ms": round(elapsed * 1000, 0),
        }
    }


@app.get("/health")
async def health():
    return {"status": "running"}


def main():
    global model, tokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--base", action="store_true", help="Use base model (no adapter)")
    parser.add_argument("--port", type=int, default=8082)
    args = parser.parse_args()

    # Load model
    ms_id = "qwen/Qwen2.5-7B-Instruct"
    model_path = snapshot_download(ms_id)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.base:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto",
            trust_remote_code=True)
        print("Loaded BASE model (bf16)")
    else:
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, quantization_config=bnb_config, device_map="auto",
            trust_remote_code=True)
        model = PeftModel.from_pretrained(model, str(ADAPTER_PATH))
        print(f"Loaded FINE-TUNED model (4-bit + LoRA adapter)")

    model.eval()
    print(f"Server on http://0.0.0.0:{args.port}")
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
