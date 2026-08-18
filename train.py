#!/usr/bin/env python
"""
QLoRA Fine-tuning of Qwen2.5-7B for Function Calling.

Uses 4-bit base model + LoRA adapters.
Training format: chat messages with system/user/assistant roles.

Usage:
    python train.py                    # default config
    python train.py --lr 2e-4 --rank 32  # custom hyperparams
"""

import json, os
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_fc")

# ── Config ──────────────────────────────────────────────────
MODEL_KEY = "qwen2.5-7b"
OUTPUT_DIR = Path(__file__).parent / "checkpoints"
DATA_DIR = Path(__file__).parent / "data"

# ── Hyperparams ─────────────────────────────────────────────
DEFAULT_HP = {
    "rank": 16,           # LoRA rank
    "alpha": 32,          # LoRA alpha
    "lr": 5e-5,           # Learning rate
    "batch_size": 4,      # Per-device batch
    "grad_accum": 4,      # Gradient accumulation → effective batch = 16
    "epochs": 1,
    "max_seq_len": 2048,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
}


def load_model_and_tokenizer():
    """Load Qwen2.5-7B in 4-bit with LoRA-ready config."""
    from modelscope import snapshot_download

    # ModelScope download
    ms_id = "qwen/Qwen2.5-7B-Instruct"
    logger.info("Loading model from ModelScope: %s", ms_id)
    model_path = snapshot_download(ms_id)

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # Training uses right-padding

    # 4-bit quantization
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
        torch_dtype=torch.bfloat16,
    )

    model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False  # Disable KV cache during training

    # LoRA
    lora_config = LoraConfig(
        r=DEFAULT_HP["rank"],
        lora_alpha=DEFAULT_HP["alpha"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


def formatting_func(example):
    """Convert chat messages to Qwen chat template text."""
    messages = example["messages"]
    text = ""
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            text += f"<|im_start|>system\n{content}<|im_end|>\n"
        elif role == "user":
            text += f"<|im_start|>user\n{content}<|im_end|>\n"
        elif role == "assistant":
            text += f"<|im_start|>assistant\n{content}<|im_end|>\n"
    return text[:8000]  # rough truncation, tokenizer will handle padding


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=DEFAULT_HP["lr"])
    parser.add_argument("--rank", type=int, default=DEFAULT_HP["rank"])
    parser.add_argument("--epochs", type=int, default=DEFAULT_HP["epochs"])
    parser.add_argument("--batch_size", type=int, default=DEFAULT_HP["batch_size"])
    args = parser.parse_args()

    hp = {**DEFAULT_HP, "lr": args.lr, "rank": args.rank,
          "epochs": args.epochs, "batch_size": args.batch_size}

    logger.info("=== QLoRA Fine-Tuning for Function Calling ===")
    logger.info("Hyperparams: %s", json.dumps(hp, indent=2))

    # Data
    logger.info("Loading data...")
    dataset = load_dataset("json", data_files={
        "train": str(DATA_DIR / "train.jsonl"),
        "validation": str(DATA_DIR / "val.jsonl"),
    })
    logger.info("Train: %d, Val: %d", len(dataset["train"]), len(dataset["validation"]))

    # Model
    model, tokenizer = load_model_and_tokenizer()

    # Training args
    output_dir = OUTPUT_DIR / f"lora_r{hp['rank']}_lr{hp['lr']}"
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=hp["batch_size"],
        per_device_eval_batch_size=hp["batch_size"],
        gradient_accumulation_steps=hp["grad_accum"],
        num_train_epochs=hp["epochs"],
        learning_rate=hp["lr"],
        warmup_steps=int(hp["warmup_ratio"] * 100),  # ~10% of steps
        weight_decay=hp["weight_decay"],
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        optim="adamw_8bit",
        lr_scheduler_type="cosine",
        report_to="none",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )

    # Trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        formatting_func=formatting_func,
    )

    logger.info("Training...")
    trainer.train()

    # Save final adapter
    final_dir = OUTPUT_DIR / "final_adapter"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    logger.info("Adapter saved to %s", final_dir)

    logger.info("=== Training Complete ===")


if __name__ == "__main__":
    main()
