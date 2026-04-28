import os
os.environ["PYTHONUTF8"] = "1"

import torch
import wandb
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset

# ── 1. Config ─────────────────────────────────────────────
MODEL_ID   = "google/gemma-3-1b-it"
OUTPUT_DIR = "./gemma-lora-output"

# ── 2. Init Weights & Biases ──────────────────────────────
wandb.init(
    project="gemma-lora-training",
    name="quick-test-run"
)

# ── 3. Load SMALL dataset (for quick training) ─────────────
print("Loading dataset...")
dataset = load_dataset("tatsu-lab/alpaca", split="train[:500]")  # only 500 samples

def format_example(row):
    input_part = f"\n{row['input']}" if row['input'] else ""
    return {
        "text": f"<start_of_turn>user\n{row['instruction']}{input_part}<end_of_turn>\n<start_of_turn>model\n{row['output']}<end_of_turn>"
    }

dataset = dataset.map(format_example)
print(f"Dataset loaded: {len(dataset)} examples")

# ── 4. 4-bit quantization ──────────────────────────────────
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# ── 5. Load model and tokenizer ───────────────────────────
print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
)

model = prepare_model_for_kbit_training(model)
model.config.use_cache = False
print("Model loaded!")

# ── 6. LoRA config ────────────────────────────────────────
lora_config = LoraConfig(
    r=8,                    # smaller = faster
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ── 7. Tokenize dataset ───────────────────────────────────
def tokenize(row):
    result = tokenizer(
        row["text"],
        truncation=True,
        max_length=256,     # shorter = faster
        padding="max_length",
    )
    result["labels"] = result["input_ids"].copy()
    return result

print("Tokenizing dataset...")
tokenized_dataset = dataset.map(tokenize, remove_columns=dataset.column_names)
tokenized_dataset.set_format("torch")
print("Tokenization done!")

# ── 8. Data collator ──────────────────────────────────────
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

# ── 9. Training arguments (FAST) ──────────────────────────
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=2,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=5,              # frequent logs for W&B
    save_strategy="no",           # no saving checkpoints (faster)
    report_to="wandb",            # ENABLE W&B
    run_name="quick-test-run",
    max_steps=50,                 # 🚀 stops early (very fast)
)

# ── 10. Trainer ───────────────────────────────────────────
trainer = Trainer(
    model=model,
    train_dataset=tokenized_dataset,
    args=training_args,
    data_collator=data_collator,
)

# ── 11. Train ─────────────────────────────────────────────
print("Starting training...")
trainer.train()

trainer.save_model(OUTPUT_DIR)
print(f"Done! Adapter saved to {OUTPUT_DIR}")

wandb.finish()