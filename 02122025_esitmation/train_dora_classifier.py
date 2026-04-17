import os
import inspect
from typing import Dict, Any

import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)
from peft import LoraConfig, get_peft_model, PeftModel, TaskType
import evaluate
import torch

# -----------------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------------
MODEL_NAME = "mlsa-iai-msu-lab/sci-rus-tiny3.5-zh"
TRAIN_PATH = r"F:\repos\telegram_ml_tldr\02122025_esitmation\train.parquet"
TEST_PATH  = r"F:\repos\telegram_ml_tldr\02122025_esitmation\test.parquet"
OUTPUT_DIR = r"F:\repos\telegram_ml_tldr\02122025_esitmation\artifacts_dora_cls"

# -----------------------------------------------------------------------------------
# Labels
# -----------------------------------------------------------------------------------
LABEL2ID = {"other": 0, "tldr": 1}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# -----------------------------------------------------------------------------------
# Hyperparams
# -----------------------------------------------------------------------------------
BATCH_SIZE = 8
LR = 2e-4
EPOCHS = 3
WARMUP_RATIO = 0.05
WEIGHT_DECAY = 0.01
GRAD_ACCUM_STEPS = 2  # effective batch size = BATCH_SIZE * GRAD_ACCUM_STEPS


# -----------------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------------
def load_data(train_path: str, test_path: str):
    print("Loading parquet data...")
    train_df = pd.read_parquet(train_path)
    test_df  = pd.read_parquet(test_path)

    # Keep only needed columns
    train_df = train_df[["post", "label"]].copy()
    test_df  = test_df[["post", "label"]].copy()

    # Map labels to ids
    train_df["label"] = train_df["label"].map(LABEL2ID)
    test_df["label"]  = test_df["label"].map(LABEL2ID)

    # Convert to HF datasets
    train_ds = Dataset.from_pandas(train_df)
    eval_ds  = Dataset.from_pandas(test_df)

    print(f"Train samples: {len(train_ds)}, Eval samples: {len(eval_ds)}")
    return train_ds, eval_ds


def tokenize_function(examples, tokenizer):
    # Truncate to avoid extremely long posts blowing up memory
    return tokenizer(examples["post"], truncation=True)


# -----------------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------------
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Artifacts will be saved to:", OUTPUT_DIR)

    # -------------------- Tokenizer & base model --------------------
    print("Loading tokenizer and base model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    print("Tokenizer and base model loaded.")

    # -------------------- Data --------------------
    train_ds, eval_ds = load_data(TRAIN_PATH, TEST_PATH)

    print("Tokenizing train dataset...")
    train_remove_cols = [c for c in train_ds.column_names if c != "label"]
    train_ds = train_ds.map(
        lambda ex: tokenize_function(ex, tokenizer),
        batched=True,
        remove_columns=train_remove_cols,
    )
    print("Train tokenized. Columns:", train_ds.column_names)

    print("Tokenizing eval dataset...")
    eval_remove_cols = [c for c in eval_ds.column_names if c != "label"]
    eval_ds  = eval_ds.map(
        lambda ex: tokenize_function(ex, tokenizer),
        batched=True,
        remove_columns=eval_remove_cols,
    )
    print("Eval tokenized. Columns:", eval_ds.column_names)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # -------------------- DoRA / LoRA PEFT --------------------
    print("Configuring DoRA / LoRA...")
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        bias="none",
        task_type=TaskType.SEQ_CLS,
        use_dora=True,  # if this errors, update `peft` or set to False
        target_modules=["Wqkv", "Wo"],   # ModernBERT attention projections
        modules_to_save=["classifier"],  # keep classifier as a normal module
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # -------------------- Metrics --------------------
    print("Loading metrics...")
    acc = evaluate.load("accuracy")
    f1 = evaluate.load("f1")
    print("Metrics loaded.")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = logits.argmax(axis=-1)
        return {
            "accuracy": acc.compute(predictions=preds, references=labels)["accuracy"],
            "f1": f1.compute(predictions=preds, references=labels, average="macro")["f1"],
        }

    # -------------------- Training args (version-safe) --------------------
    print("Preparing TrainingArguments (version-safe)...")

    # Introspect which kwargs this transformers version actually supports
    sig = inspect.signature(TrainingArguments.__init__)
    valid_params = set(sig.parameters.keys())
    supports_eval_strategy = "evaluation_strategy" in valid_params

    # Base config (works on old + new versions)
    desired_kwargs = {
        "output_dir": os.path.join(OUTPUT_DIR, "checkpoints"),
        "num_train_epochs": EPOCHS,
        "per_device_train_batch_size": BATCH_SIZE,
        "per_device_eval_batch_size": BATCH_SIZE,
        "gradient_accumulation_steps": GRAD_ACCUM_STEPS,
        "learning_rate": LR,
        "warmup_ratio": WARMUP_RATIO,
        "weight_decay": WEIGHT_DECAY,
        "logging_steps": 50,
        "fp16": torch.cuda.is_available(),
        "report_to": "none",
    }

    # If this transformers version supports evaluation_strategy, we can
    # safely enable epoch-wise eval + best-model selection.
    if supports_eval_strategy:
        desired_kwargs.update(
            {
                "evaluation_strategy": "epoch",
                "save_strategy": "epoch",
                "load_best_model_at_end": True,
                "metric_for_best_model": "f1",
                "greater_is_better": True,
            }
        )
    else:
        # Old versions: no evaluation_strategy -> don't try to use
        # load_best_model_at_end / metric_for_best_model, to avoid the
        # mismatch error you just hit. We can still set save_strategy
        # if it's supported to save checkpoints more often.
        if "save_strategy" in valid_params:
            desired_kwargs["save_strategy"] = "epoch"

    # Filter to only supported kwargs
    safe_kwargs = {k: v for k, v in desired_kwargs.items() if k in valid_params}

    print("TrainingArguments will use keys:", sorted(safe_kwargs.keys()))
    missing_keys = sorted(set(desired_kwargs.keys()) - set(safe_kwargs.keys()))
    if missing_keys:
        print("These keys are not supported by your transformers version and will be ignored:", missing_keys)

    training_args = TrainingArguments(**safe_kwargs)

    # -------------------- Trainer --------------------
    print("Building Trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("Starting training...")
    trainer.train()
    print("Training finished.")

    # -------------------- Save adapter --------------------
    print("Saving DoRA/LoRA adapter...")
    adapter_dir = os.path.join(OUTPUT_DIR, "dora_adapter")
    os.makedirs(adapter_dir, exist_ok=True)
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print("Adapter saved to:", adapter_dir)

    # -------------------- Merge adapter into base model --------------------
    print("Merging adapter into base model...")
    merged_dir = os.path.join(OUTPUT_DIR, "merged_model")
    base_model_for_merge = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    merged_model = PeftModel.from_pretrained(base_model_for_merge, adapter_dir)
    merged_model = merged_model.merge_and_unload()
    os.makedirs(merged_dir, exist_ok=True)
    merged_model.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)
    print("Merged model saved to:", merged_dir)

    # -------------------- Final eval on merged model --------------------
    print("Evaluating merged model...")
    merged_trainer = Trainer(
        model=merged_model,
        args=training_args,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    metrics = merged_trainer.evaluate()
    print("Final metrics:", metrics)

    # -------------------- Save metrics --------------------
    metrics_path = os.path.join(OUTPUT_DIR, "metrics.csv")
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    print("Metrics saved to:", metrics_path)
    print("Done. All artifacts saved under:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
