"""
DoRA fine-tuning of ai-sage/Giga-Embeddings-instruct using SimCSE contrastive loss.

Strategy:
  - Apply DoRA (Weight-Decomposed Low-Rank Adaptation) adapters to the encoder
  - Fine-tune with SimCSE-style unsupervised contrastive loss:
      anchor == positive (same sentence), dropout creates different augmentations
      MultipleNegativesRankingLoss pulls same-sentence pairs together
  - No decoder needed — works with the custom 'gigarembed' architecture

Usage:
  python dora_finetune_giga.py
"""

import os
import re
import random
import logging
from html.parser import HTMLParser

import pandas as pd
from datasets import Dataset
from sentence_transformers import SentenceTransformer, models
from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.losses import MultipleNegativesRankingLoss
from peft import LoraConfig, get_peft_model, TaskType

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "traning_data.parquet")
OUTPUT_DIR = os.path.join(BASE_DIR, "dora_giga_embeddings")

MODEL_NAME   = "ai-sage/Giga-Embeddings-instruct"
MAX_SEQ_LEN  = 512
BATCH_SIZE   = 8        # SimCSE is more memory-efficient than TSDAE (no decoder)
EPOCHS       = 1
MAX_TRAIN    = 500
DORA_RANK    = 16
DORA_ALPHA   = 32
MIN_TEXT_LEN = 20


# ── Text cleaning ──────────────────────────────────────────────────────────────

class _HTMLStripper(HTMLParser):
    def __init__(self):
        super().__init__()
        self.reset()
        self._parts = []

    def handle_data(self, d):
        self._parts.append(d)

    def get_data(self):
        return " ".join(self._parts)


def strip_html(html: str) -> str:
    s = _HTMLStripper()
    s.feed(str(html))
    text = s.get_data()
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # ── Load data ──────────────────────────────────────────────────────────────
    df = pd.read_parquet(INPUT_FILE)
    df["text_clean"] = df["html_unwrapped"].apply(strip_html)
    df = df[df["text_clean"].str.len() >= MIN_TEXT_LEN].reset_index(drop=True)
    texts = df["text_clean"].tolist()
    random.shuffle(texts)
    train_texts = texts[:MAX_TRAIN]
    print(f"Loaded {len(df)} posts → training on {len(train_texts)} texts")

    # ── Build SentenceTransformer ──────────────────────────────────────────────
    word_model = models.Transformer(MODEL_NAME, max_seq_length=MAX_SEQ_LEN,
                                    model_args={"trust_remote_code": True},
                                    tokenizer_args={"trust_remote_code": True},
                                    config_args={"trust_remote_code": True})
    pooling = models.Pooling(
        word_model.get_word_embedding_dimension(),
        pooling_mode="weightedmean",
    )
    student = SentenceTransformer(modules=[word_model, pooling])

    # ── Detect architecture for DoRA target modules ────────────────────────────
    auto_model = student[0].auto_model
    model_type = auto_model.config.model_type
    print(f"Model type: {model_type}")

    DECODER_TARGETS = {"llama", "mistral", "qwen2", "gemma", "falcon", "gpt2",
                       "gpt_neo", "bloom", "opt", "phi", "stablelm"}
    ENCODER_TARGETS = {"bert", "roberta", "xlm-roberta", "camembert",
                       "deberta", "deberta-v2", "electra", "albert"}

    if model_type in DECODER_TARGETS:
        target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]
    elif model_type in ENCODER_TARGETS:
        target_modules = ["query", "value", "key", "dense"]
    else:
        print(f"  Unknown model type '{model_type}', using q_proj/v_proj as fallback")
        target_modules = ["q_proj", "v_proj"]

    print(f"DoRA target modules: {target_modules}")

    # ── Apply DoRA adapters ────────────────────────────────────────────────────
    dora_config = LoraConfig(
        use_dora=True,
        r=DORA_RANK,
        lora_alpha=DORA_ALPHA,
        target_modules=target_modules,
        lora_dropout=0.1,   # dropout also drives SimCSE augmentation
        bias="none",
        task_type=TaskType.FEATURE_EXTRACTION,
    )
    student[0].auto_model = get_peft_model(auto_model, dora_config)
    student[0].auto_model.print_trainable_parameters()

    # ── SimCSE dataset: anchor == positive, dropout creates augmentations ──────
    train_dataset = Dataset.from_dict({
        "anchor":   train_texts,
        "positive": train_texts,   # same sentence — two different dropout masks
    })

    # ── Loss and trainer ───────────────────────────────────────────────────────
    loss = MultipleNegativesRankingLoss(student)

    args = SentenceTransformerTrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        warmup_ratio=0.1,
        fp16=True,
        logging_steps=50,
        save_strategy="no",
    )

    trainer = SentenceTransformerTrainer(
        model=student,
        args=args,
        train_dataset=train_dataset,
        loss=loss,
    )

    print(f"\nStarting DoRA fine-tuning (SimCSE): {EPOCHS} epoch(s), batch={BATCH_SIZE}")
    trainer.train()

    # ── Save adapter weights ───────────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    student[0].auto_model.save_pretrained(OUTPUT_DIR)
    print(f"\nDoRA adapters saved to: {OUTPUT_DIR}")
    print("Next: run s3_giga.py to compare original vs fine-tuned")
