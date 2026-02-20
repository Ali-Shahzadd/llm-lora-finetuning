import os
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model

# =========================
# CONFIG
# =========================
MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"
DATA_PATH = "data/train.jsonl"
OUTPUT_DIR = "adapters/lora"
MAX_LENGTH = 128

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# LOAD TOKENIZER
# =========================
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=False
)

# 🔥 REQUIRED for causal LMs
tokenizer.pad_token = tokenizer.eos_token

# =========================
# LOAD MODEL (4-bit)
# =========================
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    load_in_4bit=True,
    device_map="auto",
    torch_dtype=torch.float16
)

# =========================
# LOAD DATASET
# =========================
dataset = load_dataset("json", data_files=DATA_PATH)["train"]

def format_prompt(example):
    prompt = (
        "### Instruction:\n"
        f"{example['instruction']}\n\n"
        "### Response:\n"
        f"{example['response']}"
    )

    tokens = tokenizer(
        prompt,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
    )

    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

dataset = dataset.map(
    format_prompt,
    remove_columns=dataset.column_names
)

# =========================
# LoRA CONFIG (FAST MODE)
# =========================
lora_config = LoraConfig(
    r=4,
    lora_alpha=8,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)

# =========================
# TRAINING ARGS (RESUME ENABLED)
# =========================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=2,
    num_train_epochs=1,
    learning_rate=2e-4,
    fp16=True,

    logging_steps=100,
    save_strategy="steps",
    save_steps=50,              # 🔥 checkpoint every 50 steps
    save_total_limit=2,

    report_to="none",
    remove_unused_columns=False,
)

# =========================
# TRAINER
# =========================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
)

# =========================
# RESUME LOGIC (IMPORTANT)
# =========================
last_checkpoint = None
if os.path.isdir(OUTPUT_DIR):
    checkpoints = [
        os.path.join(OUTPUT_DIR, d)
        for d in os.listdir(OUTPUT_DIR)
        if d.startswith("checkpoint")
    ]
    if checkpoints:
        last_checkpoint = sorted(checkpoints)[-1]
        print(f"🔁 Resuming from checkpoint: {last_checkpoint}")

trainer.train(resume_from_checkpoint=last_checkpoint)

# =========================
# SAVE FINAL LoRA ADAPTER
# =========================
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\n✅ Training complete. LoRA adapter saved to:", OUTPUT_DIR)
