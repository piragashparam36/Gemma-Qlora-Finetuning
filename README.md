# 🧠 Local LLM Fine-Tuning with QLoRA + Gemma 3

> Fine-tune a large language model on a consumer GPU (8GB VRAM) using 4-bit quantization and LoRA adapters — no cloud, no expensive hardware.

---

## 📋 Table of Contents

- [Hardware & Stack](#hardware--stack)
- [What is Fine-Tuning?](#what-is-fine-tuning)
- [Core Concepts](#core-concepts)
  - [4-bit Quantization](#1-4-bit-quantization)
  - [LoRA Adapters](#2-lora-adapters)
  - [The Training Loop](#3-the-training-loop)
- [Hyperparameters Explained](#hyperparameters-explained)
- [Full Pipeline](#full-pipeline)
- [The Training Script](#the-training-script)
- [Live Monitoring with W&B](#live-monitoring-with-wb)
- [What Gets Saved](#what-gets-saved)
- [Loading Your Trained Model](#loading-your-trained-model)
- [Optimization Strategy Comparison](#optimization-strategy-comparison)
- [Limitations](#limitations)
- [Next Steps](#next-steps)
- [References](#references)

---

## Hardware & Stack

| Component | Details |
|---|---|
| **GPU** | NVIDIA RTX 4070 Laptop — 8GB VRAM |
| **OS** | Windows 11 + Conda environment |
| **Model** | `google/gemma-3-1b-it` |
| **Dataset** | Alpaca 52k (`tatsu-lab/alpaca`) |
| **Technique** | QLoRA — 4-bit quantization + LoRA adapters |
| **Key Libraries** | `transformers`, `peft`, `bitsandbytes`, `wandb` |

---

## What is Fine-Tuning?

A pre-trained model like Gemma has already processed hundreds of billions of tokens from the internet. It knows language, facts, and reasoning — but it talks generically. It doesn't know your domain, your tone, or your specific task.

**Fine-tuning** continues training the model on a smaller, task-specific dataset so it learns to behave exactly the way you want.

```
Pre-trained Gemma          →       Fine-tuned Gemma
"I know everything"        →       "I know everything + your style/domain"
Generic responses          →       Targeted, consistent behavior
```

> 💡 **Analogy:** Gemma is a person who has read the entire internet. Fine-tuning is sitting with them for a few hours and saying *"when someone asks you X, answer like Y"*. They don't forget everything they know — they just learn your pattern.

### Full Fine-Tuning vs LoRA

| Aspect | Full Fine-Tuning | LoRA (What We Use) |
|---|---|---|
| Weights Modified | All 1–70 billion | ~0.1% via adapters |
| GPU Memory Required | 24–80 GB VRAM | 6–8 GB VRAM |
| Training Speed | Very slow | Fast |
| Output File Size | Full model (GBs) | Small adapter (~50–100MB) |
| Risk of Overfitting | Higher | Lower |
| Quality vs Full FT | Best possible | 90–95% |

---

## Core Concepts

### 1. 4-bit Quantization

Every weight (number) inside a neural network is stored in memory. Normally each uses **32 bits**. Quantization shrinks this — trading a tiny amount of precision for a massive reduction in memory usage.

| Format | Bits/Weight | Gemma 3B Memory | Fits 8GB VRAM? |
|---|---|---|---|
| float32 (default) | 32 | ~12 GB | ❌ Can't even load |
| float16 (half) | 16 | ~6 GB | ⚠️ No room to train |
| int8 | 8 | ~3 GB | ✅ Tight |
| **nf4 / QLoRA** | **4** | **~1.5 GB** | **✅ 6.5 GB free for training** |

The `nf4` (NormalFloat4) format used in QLoRA is not naive rounding. It distributes its 16 possible values to match how neural network weights are naturally spread — minimizing precision loss where it matters most.

In code:
```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",            # NormalFloat4 — best for LLMs
    bnb_4bit_compute_dtype=torch.float16,  # compute in fp16 for speed
    bnb_4bit_use_double_quant=True,        # quantize the quantization constants too
)
```

---

### 2. LoRA Adapters

LoRA stands for **Low-Rank Adaptation**. Instead of modifying Gemma's billions of weights, you attach small trainable "adapter" matrices alongside specific layers. The original model stays completely **frozen**.

**The math:**

Normally the model computes:
```
output = W × input          (W = frozen, huge matrix)
```

LoRA adds a parallel path:
```
output = W × input + (A × B) × input
                     ↑
              only A and B are trained
```

| Component | Size Example | Role | Trained? |
|---|---|---|---|
| W (original) | 4096 × 4096 = 16M params | Core model knowledge | ❌ Frozen |
| A (LoRA down) | 4096 × 16 = 65k params | Compress input to rank r | ✅ Yes |
| B (LoRA up) | 16 × 4096 = 65k params | Expand back to full size | ✅ Yes |

**Rank (`r`)** controls adapter capacity:
- `r=4` — tiny, very fast, good for simple style changes
- `r=8` — fast, good for most instruction tasks *(we use this)*
- `r=16` — sweet spot for complex tasks
- `r=64` — high capacity, slower, more VRAM

**Target modules** — we attach LoRA to `q_proj` and `v_proj` (the attention layers). These are where the model forms its "understanding" of context — highest leverage for teaching new behavior.

In code:
```python
lora_config = LoraConfig(
    r=8,                                    # rank — adapter capacity
    lora_alpha=16,                          # scaling = lora_alpha / r = 2.0
    target_modules=["q_proj", "v_proj"],    # which layers to adapt
    lora_dropout=0.05,                      # 5% dropout prevents overfitting
    bias="none",
    task_type="CAUSAL_LM",
)
```

---

### 3. The Training Loop

Inside `trainer.train()`, your GPU runs this loop thousands of times:

| Step | What Happens | Why It Matters |
|---|---|---|
| **1. Pick batch** | Grab 1 example from Alpaca | `batch_size=1` forced by 8GB VRAM |
| **2. Forward pass** | Model predicts answer token by token | It doesn't see the answer — it guesses |
| **3. Compute loss** | Measure how wrong the prediction was | High loss = wrong, low loss = right |
| **4. Backward pass** | PyTorch computes gradients for LoRA weights only | Frozen weights are skipped entirely |
| **5. Optimizer step** | Nudge LoRA weights to reduce loss | Size of nudge = `learning_rate` |

> 📉 When you see `loss: 2.4 → 2.1 → 1.8` in the logs — that is your model learning. Each step it gets slightly better at predicting the correct answer.

---

## Hyperparameters Explained

> ⚠️ **Golden rule:** Change one hyperparameter at a time. If you change learning rate AND rank together and something breaks, you won't know which caused it.

| Parameter | Our Value | Effect if Too High | Effect if Too Low |
|---|---|---|---|
| `learning_rate` | `2e-4` | Loss spikes, diverges | Trains too slowly |
| `num_train_epochs` | `1` | Memorizes data (overfitting) | Barely learns |
| `per_device_train_batch_size` | `1` | Out of memory | N/A on 8GB |
| `gradient_accumulation_steps` | `2` | Slower training | Noisier updates |
| `r` (LoRA rank) | `8` | More VRAM, slower | Too simple to learn |
| `lora_alpha` | `16` | Aggressive, unstable | Adapter too weak |
| `max_length` (tokens) | `256` | Out of memory | Cuts off answers |
| `max_steps` | `50` (test run) | Hours of training | Barely any learning |

**Effective batch size** = `per_device_train_batch_size × gradient_accumulation_steps` = `1 × 2 = 2`

Gradient accumulation simulates a larger batch by accumulating gradients over multiple steps before updating weights — without needing extra VRAM.

---

## Full Pipeline

```
Alpaca Dataset (52k examples)
        ↓
Format into Gemma chat template
<start_of_turn>user ... <end_of_turn>
<start_of_turn>model ... <end_of_turn>
        ↓
Tokenize (text → integer token IDs)
        ↓
Load Gemma 3 1B in 4-bit (nf4)     ← ~1.5 GB VRAM
        ↓
Attach LoRA adapters (r=8)          ← ~0.1 GB VRAM
        ↓
Training loop (forward → loss → backward → update)
        ↓
Save LoRA adapter (~50 MB)
        ↓
Load base model + adapter for inference
```

---

## The Training Script

```python
import os
os.environ["PYTHONUTF8"] = "1"
# Forces UTF-8 on Windows — prevents TRL crash on special characters

import torch
import wandb
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    BitsAndBytesConfig, TrainingArguments,
    Trainer, DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset

# ── Config ────────────────────────────────────────────────
MODEL_ID   = "google/gemma-3-1b-it"
OUTPUT_DIR = "./gemma-lora-output"

# ── W&B Init ──────────────────────────────────────────────
wandb.init(project="gemma-lora-training", name="quick-test-run")

# ── Dataset ───────────────────────────────────────────────
# Use split="train" for full 52k — split="train[:500]" for quick test
dataset = load_dataset("tatsu-lab/alpaca", split="train[:500]")

def format_example(row):
    input_part = f"\n{row['input']}" if row['input'] else ""
    return {
        "text": f"<start_of_turn>user\n{row['instruction']}{input_part}<end_of_turn>\n"
                f"<start_of_turn>model\n{row['output']}<end_of_turn>"
    }

dataset = dataset.map(format_example)

# ── 4-bit Quantization ────────────────────────────────────
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# ── Load Model & Tokenizer ────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
)
model = prepare_model_for_kbit_training(model)  # enables gradient checkpointing
model.config.use_cache = False

# ── LoRA Adapters ─────────────────────────────────────────
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# Output: trainable params: ~740k || all params: ~1B || trainable%: ~0.07%

# ── Tokenize Dataset ──────────────────────────────────────
def tokenize(row):
    result = tokenizer(
        row["text"],
        truncation=True,
        max_length=256,       # shorter = faster; use 512 for full training
        padding="max_length",
    )
    result["labels"] = result["input_ids"].copy()
    return result

tokenized_dataset = dataset.map(tokenize, remove_columns=dataset.column_names)
tokenized_dataset.set_format("torch")

# ── Data Collator ─────────────────────────────────────────
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
# mlm=False = causal LM (predict next token), not masked LM (BERT-style)

# ── Training Arguments ────────────────────────────────────
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=2,   # effective batch = 2
    learning_rate=2e-4,
    fp16=True,
    logging_steps=5,
    save_strategy="no",              # set to "epoch" for full training
    report_to="wandb",
    run_name="quick-test-run",
    optim="paged_adamw_8bit",        # 8-bit optimizer saves ~2GB VRAM
    max_steps=50,                    # remove this line for full training
)

# ── Trainer ───────────────────────────────────────────────
trainer = Trainer(
    model=model,
    train_dataset=tokenized_dataset,
    args=training_args,
    data_collator=data_collator,
)

# ── Train ─────────────────────────────────────────────────
trainer.train()
trainer.save_model(OUTPUT_DIR)
wandb.finish()
```

---

## Live Monitoring with W&B

W&B (Weights & Biases) gives you a live browser dashboard — exactly like YOLO's training monitor.

**Setup:**
```bash
pip install wandb
wandb login        # paste your API key from wandb.ai/settings
```

**Dashboard metrics to watch:**

| Metric | Healthy Sign |
|---|---|
| `train/loss` | Steadily decreasing |
| `train/grad_norm` | Stable, not exploding above 10 |
| `train/learning_rate` | Smooth curve |
| `System/GPU Memory` | Stays under 8GB |

> 💡 If loss stops decreasing, the model may have converged, or your learning rate is too low. Try halving the learning rate or adding more diverse data.

---

## What Gets Saved

```
gemma-lora-output/
├── adapter_config.json           # LoRA config (r, alpha, target_modules)
├── adapter_model.safetensors     # trained LoRA weights (~50MB)
└── training_args.bin             # training arguments used

# Base model cached separately at:
C:\Users\YOU\.cache\huggingface\hub\models--google--gemma-3-1b-it\
```

> The adapter is only ~50MB. You need both the base model AND the adapter to run inference.

---

## Loading Your Trained Model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import torch

MODEL_ID = "google/gemma-3-1b-it"
ADAPTER  = "./gemma-lora-output"

bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
tokenizer  = AutoTokenizer.from_pretrained(MODEL_ID)
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, quantization_config=bnb_config, device_map="auto"
)

# Attach your LoRA adapter on top of the base model
model = PeftModel.from_pretrained(base_model, ADAPTER)

def ask(question):
    prompt = f"<start_of_turn>user\n{question}<end_of_turn>\n<start_of_turn>model\n"
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=200, temperature=0.7, do_sample=True)
    print(tokenizer.decode(out[0], skip_special_tokens=True))

ask("What is photosynthesis?")
```

**Optional — merge adapter into base model for standalone deployment:**
```python
merged = model.merge_and_unload()
merged.save_pretrained("./merged-model")
# ./merged-model is now a complete standalone model — no adapter file needed
```

---

## Optimization Strategy Comparison

| Strategy | VRAM Needed | Speed | Quality | Best For |
|---|---|---|---|---|
| Full Fine-Tuning | 80GB+ | Very slow | Best | Research labs |
| LoRA | 16GB+ | Fast | 95%+ of full FT | Mid-range GPUs |
| **QLoRA (ours)** | **6–8GB** | **Very fast** | **90–95%** | **Consumer GPUs** |
| GGUF Quantization | CPU only | Slow inference | Good | CPU deployment |

---

## Limitations

**LoRA adapters are model-specific**
You cannot reuse a LoRA adapter across different models. An adapter trained on `gemma-3-1b-it` will not work on `llama-3-8b` or even `gemma-3-4b-it`. The weight shapes must match exactly.

**Small dataset = limited generalization**
500 examples (our test run) trains fast but generalizes poorly. For real use cases, aim for 1,000–10,000 high-quality, diverse examples.

**Quantization trade-off**
4-bit quantization introduces a small precision loss. For most instruction-following tasks this is invisible. For precise math or code generation you may notice slightly degraded accuracy vs the full-precision model.

---

## Next Steps

**Immediate**
- [ ] Remove `max_steps=50` and run full training on all 52k Alpaca examples
- [ ] Test your adapter — compare answers to the base model side by side
- [ ] Increase rank to `r=16` and compare quality vs speed

**Intermediate**
- [ ] Build a custom dataset specific to your domain (instruction/response JSON format)
- [ ] Try `google/gemma-3-4b-it` — still fits your GPU with QLoRA
- [ ] Add evaluation on a held-out test split to measure real generalization

**Advanced**
- [ ] Deploy with FastAPI — expose your model as a REST API endpoint
- [ ] Benchmark with [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) (HellaSwag, MMLU, TruthfulQA)
- [ ] Explore DPO (Direct Preference Optimization) for RLHF-style alignment

---

## References

- [QLoRA paper](https://arxiv.org/abs/2305.14314) — Dettmers et al. 2023
- [LoRA paper](https://arxiv.org/abs/2106.09685) — Hu et al. 2021
- [Gemma model](https://huggingface.co/google/gemma-3-1b-it) — HuggingFace
- [Alpaca dataset](https://huggingface.co/datasets/tatsu-lab/alpaca) — HuggingFace
- [PEFT library](https://github.com/huggingface/peft) — HuggingFace
- [BitsAndBytes](https://github.com/TimDettmers/bitsandbytes) — Tim Dettmers
- [Weights & Biases](https://wandb.ai) — experiment tracking

---

*Built on RTX 4070 Laptop (8GB) · Windows 11 · Conda · Python 3.10*
