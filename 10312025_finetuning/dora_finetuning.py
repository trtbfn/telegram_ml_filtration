"""
DoRA fine-tuning for binary classification, but save ONLY the embedding model.
- Trains with a classifier head
- Saves: (1) adapters-only (no classifier), (2) merged encoder-only checkpoint
"""

import os
import numpy as np
import pandas as pd
import torch
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModel,  # for usage example after export
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    __version__ as HF_VER,
    AutoConfig
)
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from packaging import version

# ================== CONFIG ==================
LABELED_POSTS_PATH = r"F:\repos\telegram_ml_tldr\10312025_finetuning\labeled_posts_corrected.parquet"
TEXT_COL = "html_unwrapped"
LABEL_COL = "label"   # 'tldr' / 'other'
BASE_MODEL = "ai-forever/ru-en-RoSBERTa"

OUT_ADAPTER_DIR = r"F:\repos\telegram_ml_tldr\10312025_finetuning\dora_cls_adapters_no_head"
OUT_MERGED_ENCODER_DIR = r"F:\repos\telegram_ml_tldr\10312025_finetuning\dora_merged_encoder_only"

MAX_LEN = 512
BATCH_SIZE = 16
GRAD_ACCUM = 2
EPOCHS = 3
LR = 2e-4
WARMUP_RATIO = 0.06
SEED = 42
WEIGHT_DECAY = 0.0

# DoRA (LoRA) config
TARGET_MODULES = ["query", "value"]   # start light; can add "key","dense" later
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.1
USE_DORA = True
# ============================================

def build_and_run():
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8

    # -------- data --------
    df = pd.read_parquet(LABELED_POSTS_PATH)
    df = df[[TEXT_COL, LABEL_COL]].dropna()
    df[TEXT_COL] = df[TEXT_COL].astype(str)
    df = df[df[TEXT_COL].str.strip() != ""]

    label2id = {"other": 0, "tldr": 1}
    id2label = {v: k for k, v in label2id.items()}
    df["labels"] = df[LABEL_COL].map(label2id).astype(int)

    train_df, test_df = train_test_split(df, test_size=0.1, random_state=SEED, stratify=df["labels"])
    train_df, val_df  = train_test_split(train_df, test_size=0.1111, random_state=SEED, stratify=train_df["labels"])

    ds = DatasetDict({
        "train": Dataset.from_pandas(train_df, preserve_index=False),
        "validation": Dataset.from_pandas(val_df, preserve_index=False),
        "test": Dataset.from_pandas(test_df, preserve_index=False),
    })

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token  # RoBERTa-style


    def tok_fn(batch):
        return tok(batch[TEXT_COL], truncation=True, max_length=MAX_LEN, padding=False)

    # keep 'labels' column; remove only text + human-readable label
    ds = ds.map(tok_fn, batched=True, remove_columns=[TEXT_COL, LABEL_COL])
    collator = DataCollatorWithPadding(tokenizer=tok)

    # -------- model + DoRA (temp classifier head for supervision) --------
    base = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=2, label2id=label2id, id2label=id2label
    )

    peft_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES,
        use_dora=USE_DORA,
        bias="none",
        modules_to_save=None,  # IMPORTANT: do NOT save classifier with adapters
    )
    model = get_peft_model(base, peft_cfg)

    # ensure configs match tokenizer
    model.config.pad_token_id = tok.pad_token_id
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        gen_cfg.pad_token_id = tok.pad_token_id

    # -------- metrics --------
    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        # transformers sometimes returns (logits, ) in newer versions
        if isinstance(preds, (list, tuple)):
            preds = preds[0]
        preds = np.argmax(preds, axis=1)
        acc = accuracy_score(labels, preds)
        p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
        return {"accuracy": acc, "precision": p, "recall": r, "f1": f1}

    # -------- training args (version-safe eval arg) --------
    args_kwargs = dict(
        output_dir=OUT_ADAPTER_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        num_train_epochs=EPOCHS,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        eval_steps=500,
        logging_steps=100,
        save_steps=1000,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        lr_scheduler_type="cosine",
        report_to="none",
        seed=SEED,
        bf16=bf16,
        fp16=(torch.cuda.is_available() and not bf16),
        dataloader_num_workers=0,   # Windows-safe; raise after main-guard if you want
    )
    # if version.parse(HF_VER) >= version.parse("4.31.0"):
    #     args_kwargs["evaluation_strategy"] = "steps"
    # else:
    args_kwargs["eval_strategy"] = "steps"

    args = TrainingArguments(**args_kwargs)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        tokenizer=tok,          # ok; future deprecation warns only (use processing_class on v5+)
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    print(trainer.evaluate(ds["test"]))

    # -------- save adapters ONLY (no classifier) --------
    os.makedirs(OUT_ADAPTER_DIR, exist_ok=True)
    model.save_pretrained(OUT_ADAPTER_DIR)
    tok.save_pretrained(OUT_ADAPTER_DIR)
    print(f"✓ Adapters saved (no classifier): {OUT_ADAPTER_DIR}")

    # -------- save MERGED ENCODER-ONLY checkpoint --------
    # 1) Merge adapters into base weights
    merged = model.merge_and_unload()  # AutoModelForSequenceClassification w/ merged weights

    # 2) Extract the encoder (drop classifier) and save as an embedding model
    # For RoBERTa arch, the encoder module is `merged.roberta`
    encoder = merged.roberta
    os.makedirs(OUT_MERGED_ENCODER_DIR, exist_ok=True)
    encoder.save_pretrained(OUT_MERGED_ENCODER_DIR)
    tok.save_pretrained(OUT_MERGED_ENCODER_DIR)
    print(f"✓ Merged encoder-only (no classifier) saved to: {OUT_MERGED_ENCODER_DIR}")

    # -------- usage hints --------
    print("\nUsage — adapters only (attach to base if you ever need to re-train):")
    print("from transformers import AutoModel, AutoTokenizer")
    print("from peft import PeftModel")
    print(f"tok = AutoTokenizer.from_pretrained('{BASE_MODEL}')")
    print(f"base = AutoModel.from_pretrained('{BASE_MODEL}')  # encoder only")
    print(f"model = PeftModel.from_pretrained(base, '{OUT_ADAPTER_DIR}')  # no classifier head saved")

    print("\nUsage — merged encoder-only for embeddings:")
    print("from transformers import AutoModel, AutoTokenizer")
    print(f"tok = AutoTokenizer.from_pretrained('{OUT_MERGED_ENCODER_DIR}')")
    print(f"enc = AutoModel.from_pretrained('{OUT_MERGED_ENCODER_DIR}')  # RobertaModel")

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()  # Windows-safe
    build_and_run()
