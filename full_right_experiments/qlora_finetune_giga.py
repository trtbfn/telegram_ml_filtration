"""
QLoRA fine-tuning of Giga-Embeddings-instruct on the full TLDR dataset.

Training objective
------------------
SimCSE-style unsupervised contrastive learning:
  - Each TLDR post is passed twice through the model (different dropout masks → positive pair)
  - All other texts in the batch serve as in-batch negatives
  - Loss: CachedMultipleNegativesRankingLoss (large effective batch via gradient caching)

Why CachedMNRL over plain MNRL:
  Topic modeling benefits from large batches (more negatives = stronger signal).
  Caching sub-batches allows a large virtual batch without OOM.

False-negative mitigation:
  Texts are shuffled at dataset level so posts from the same channel are unlikely
  to appear in the same mini-batch (cheap heuristic).

Outputs
-------
qlora_giga_adapters/    LoRA adapter weights (load with PeftModel)
qlora_giga_merged/      Full merged model ready for SentenceTransformer.from_pretrained()

Run
---
    python qlora_finetune_giga.py
"""

import os
import random

import torch
import pandas as pd
from datasets import Dataset
from sentence_transformers import SentenceTransformer, models, losses, training_args
from sentence_transformers.training_args import SentenceTransformerTrainingArguments
from sentence_transformers.trainer import SentenceTransformerTrainer
from transformers import BitsAndBytesConfig
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "refined_labels_data", "grouped_tldr.parquet")
OUTPUT_DIR = os.path.join(BASE_DIR, "qlora_giga_adapters")
MERGED_DIR = os.path.join(BASE_DIR, "qlora_giga_merged")

MODEL_NAME  = "ai-sage/Giga-Embeddings-instruct"

# ── Training hyperparams ──────────────────────────────────────────────────────
MAX_SEQ_LEN        = 1024
BATCH_SIZE         = 16        # per-device train batch
CACHE_MINI_BATCH   = 16        # CachedMNRL cache chunk size
GRAD_ACCUM         = 4         # effective batch = BATCH_SIZE * GRAD_ACCUM = 64
EPOCHS             = 1
LR                 = 2e-4
WARMUP_RATIO       = 0.05
MIN_TEXT_LEN       = 20

# ── QLoRA config ──────────────────────────────────────────────────────────────
LORA_R       = 16
LORA_ALPHA   = 32
LORA_DROPOUT = 0.1
# "all-linear" targets every linear layer — works for any architecture
LORA_TARGET  = "all-linear"

SEED = 42


# ── Data ──────────────────────────────────────────────────────────────────────

def load_texts() -> list[str]:
    df = pd.read_parquet(INPUT_FILE)
    df = df[df["text_clean"].str.len() >= MIN_TEXT_LEN].reset_index(drop=True)

    # Shuffle per channel to spread same-channel posts across batches
    # → reduces false negatives inside a mini-batch
    texts = []
    for _, grp in df.groupby("channel"):
        chunk = grp["text_clean"].tolist()
        random.shuffle(chunk)
        texts.extend(chunk)
    random.shuffle(texts)

    print(f"  Loaded {len(texts)} texts after filtering")
    return texts


def make_dataset(texts: list[str]) -> Dataset:
    """SimCSE format: anchor == positive (same text, different dropout)."""
    return Dataset.from_dict({"anchor": texts, "positive": texts})


# ── Model ─────────────────────────────────────────────────────────────────────

def build_qlora_model() -> SentenceTransformer:
    print("  Configuring 4-bit quantization (QLoRA)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,   # nested quantization saves a bit more memory
    )

    print(f"  Loading {MODEL_NAME} in 4-bit...")
    word_model = models.Transformer(
        MODEL_NAME,
        max_seq_length=MAX_SEQ_LEN,
        model_args={
            "quantization_config": bnb_config,
            "trust_remote_code": True,
        },
        tokenizer_args={"trust_remote_code": True},
        config_args={"trust_remote_code": True},
    )

    # Required before applying LoRA to a quantized model
    word_model.auto_model = prepare_model_for_kbit_training(
        word_model.auto_model,
        use_gradient_checkpointing=True,
    )

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET,
        bias="none",
        task_type=TaskType.FEATURE_EXTRACTION,
    )
    word_model.auto_model = get_peft_model(word_model.auto_model, lora_config)
    word_model.auto_model.print_trainable_parameters()

    pooling = models.Pooling(
        word_model.get_word_embedding_dimension(),
        pooling_mode="weightedmean",
    )

    return SentenceTransformer(modules=[word_model, pooling])


# ── Train ─────────────────────────────────────────────────────────────────────

def train(model: SentenceTransformer, dataset: Dataset):
    loss = losses.CachedMultipleNegativesRankingLoss(
        model,
        mini_batch_size=CACHE_MINI_BATCH,
    )

    args = SentenceTransformerTrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        warmup_ratio=WARMUP_RATIO,
        bf16=True,
        tf32=True,
        dataloader_drop_last=True,   # keeps batch sizes uniform (important for MNRL)
        seed=SEED,
        save_strategy="epoch",
        logging_steps=50,
        report_to="none",
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        loss=loss,
    )

    print("\nStarting training...")
    trainer.train()
    return trainer


# ── Save ──────────────────────────────────────────────────────────────────────

def save_adapters(model: SentenceTransformer):
    """Save LoRA adapters only — smallest footprint, reload with PeftModel."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    peft_model = model[0].auto_model
    peft_model.save_pretrained(OUTPUT_DIR)
    model[0].tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"  LoRA adapters saved → {OUTPUT_DIR}")


def save_merged(model: SentenceTransformer):
    """Merge LoRA weights into base and save as a standard SentenceTransformer."""
    print("  Merging LoRA weights into base model...")
    peft_model = model[0].auto_model
    merged = peft_model.merge_and_unload()
    model[0].auto_model = merged

    os.makedirs(MERGED_DIR, exist_ok=True)
    model.save(MERGED_DIR)
    print(f"  Merged model saved → {MERGED_DIR}")
    print(f"  Load later with: SentenceTransformer('{MERGED_DIR}', trust_remote_code=True)")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    random.seed(SEED)
    torch.manual_seed(SEED)

    print(f"Loading data from {INPUT_FILE}")
    texts = load_texts()
    dataset = make_dataset(texts)
    print(f"  Dataset size: {len(dataset)} pairs (anchor == positive, SimCSE dropout)")

    print(f"\nBuilding QLoRA model...")
    model = build_qlora_model()

    trainer = train(model, dataset)

    print("\nSaving...")
    save_adapters(model)
    save_merged(model)

    print(f"\nDone.")
    print(f"  Adapters: {OUTPUT_DIR}")
    print(f"  Merged:   {MERGED_DIR}")
    print(f"\nTo use in topic_modeling_run.py, set MODEL_NAME = '{MERGED_DIR}'")
