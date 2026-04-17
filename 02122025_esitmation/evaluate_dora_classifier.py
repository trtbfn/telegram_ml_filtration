"""
Evaluate the trained merged model on the test set with detailed metrics.
- Uses the merged model saved at artifacts_dora_cls/merged_model
- Reads test data from test.parquet (columns: post, label)
- Outputs overall metrics, per-class report, confusion matrix, and ROC-AUC

Run:
    python evaluate_dora_classifier.py
"""

import os
import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, DataCollatorWithPadding, TrainingArguments
import evaluate
import torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# Paths
MERGED_MODEL_DIR = r"F:\repos\telegram_ml_tldr\02122025_esitmation\artifacts_dora_cls\merged_model"
TEST_PATH = r"F:\repos\telegram_ml_tldr\02122025_esitmation\test.parquet"
OUTPUT_DIR = r"F:\repos\telegram_ml_tldr\02122025_esitmation\artifacts_dora_cls"

LABEL2ID = {"other": 0, "tldr": 1}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

BATCH_SIZE = 16
MAX_LENGTH = 512


def load_data(test_path: str):
    df = pd.read_parquet(test_path)
    df = df[["post", "label"]].copy()
    df["label"] = df["label"].map(LABEL2ID)
    return Dataset.from_pandas(df)


def tokenize_function(examples, tokenizer):
    return tokenizer(examples["post"], truncation=True, max_length=MAX_LENGTH)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading tokenizer and merged model from:", MERGED_MODEL_DIR)
    tokenizer = AutoTokenizer.from_pretrained(MERGED_MODEL_DIR, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(MERGED_MODEL_DIR)

    print("Loading test data...")
    eval_ds = load_data(TEST_PATH)
    print(f"Eval samples: {len(eval_ds)}")
    eval_ds = eval_ds.map(
        lambda ex: tokenize_function(ex, tokenizer),
        batched=True,
        remove_columns=[c for c in eval_ds.column_names if c != "label"],
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Metrics
    acc = evaluate.load("accuracy")
    f1 = evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = logits.argmax(axis=-1)
        return {
            "accuracy": acc.compute(predictions=preds, references=labels)["accuracy"],
            "f1": f1.compute(predictions=preds, references=labels, average="macro")["f1"],
        }

    # Minimal TrainingArguments for prediction
    predict_args = TrainingArguments(
        output_dir=os.path.join(OUTPUT_DIR, "eval_tmp"),
        per_device_eval_batch_size=BATCH_SIZE,
        dataloader_drop_last=False,
        dataloader_num_workers=0,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=predict_args,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("Running evaluation...")
    pred_out = trainer.predict(eval_ds)
    metrics = pred_out.metrics
    print("Base metrics:", metrics)

    # Save base metrics
    base_metrics_path = os.path.join(OUTPUT_DIR, "metrics_eval_base.csv")
    pd.DataFrame([metrics]).to_csv(base_metrics_path, index=False)
    print("Base metrics saved to:", base_metrics_path)

    preds = pred_out.predictions.argmax(axis=-1)
    labels = pred_out.label_ids
    probs = torch.softmax(torch.tensor(pred_out.predictions), dim=-1).numpy()

    # Detailed metrics
    report = classification_report(
        labels,
        preds,
        target_names=[ID2LABEL[0], ID2LABEL[1]],
        output_dict=True,
        digits=4,
    )
    report_df = pd.DataFrame(report).transpose()
    report_path = os.path.join(OUTPUT_DIR, "metrics_detailed_eval.csv")
    report_df.to_csv(report_path)

    cm = confusion_matrix(labels, preds)
    cm_df = pd.DataFrame(
        cm,
        index=[f"actual_{ID2LABEL[0]}", f"actual_{ID2LABEL[1]}"],
        columns=[f"pred_{ID2LABEL[0]}", f"pred_{ID2LABEL[1]}"],
    )
    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix_eval.csv")
    cm_df.to_csv(cm_path)

    try:
        roc_auc = roc_auc_score(labels, probs[:, 1])
    except Exception:
        roc_auc = float("nan")

    summary_df = pd.DataFrame(
        [
            {
                "accuracy": metrics.get("test_accuracy") or metrics.get("eval_accuracy"),
                "f1_macro": metrics.get("test_f1") or metrics.get("eval_f1"),
                "roc_auc": roc_auc,
            }
        ]
    )
    summary_path = os.path.join(OUTPUT_DIR, "metrics_summary_eval.csv")
    summary_df.to_csv(summary_path, index=False)

    print("Saved detailed evaluation to:")
    print("  ", base_metrics_path)
    print("  ", report_path)
    print("  ", cm_path)
    print("  ", summary_path)
    print("Done.")


if __name__ == "__main__":
    main()


