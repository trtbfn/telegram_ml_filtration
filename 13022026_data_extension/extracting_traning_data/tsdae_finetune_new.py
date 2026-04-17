"""
TSDAE fine-tuning for domain adaptation — new larger models.

Models:
  - Alibaba-NLP/gte-multilingual-base   (8192 ctx, multilingual)
  - deepvk/USER2-base                   (512 ctx, Russian-optimised)
  - Snowflake/snowflake-arctic-embed-m-v2.0 (512 ctx, multilingual)

Full post text is used (no aggressive truncation).
Smaller batch size to fit GPU memory with larger models.

Usage:
  python tsdae_finetune_new.py
"""

import os
import re
from html.parser import HTMLParser

import pandas as pd
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, models
from sentence_transformers.datasets import DenoisingAutoEncoderDataset
from sentence_transformers.losses import DenoisingAutoEncoderLoss

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "traning_data.parquet")

# (model_name, max_seq_length, batch_size, trust_remote_code)
# TSDAE requires a CausalLM decoder — only works with classic BERT/RoBERTa.
# ModernBERT (USER2-base) and custom-code models (GTE, Snowflake) are NOT compatible.
# This script is kept for reference; run berttopic_new_models.py for the comparison.
MODELS = [
    # ("Alibaba-NLP/gte-multilingual-base",        512, 4, True),   # no CausalLM head
    # ("deepvk/USER2-base",                         512, 8, False),  # ModernBERT — no CausalLM
    # ("Snowflake/snowflake-arctic-embed-m-v2.0",   512, 8, True),   # no CausalLM head
]

EPOCHS = 1
MIN_TEXT_LEN = 20


# ── Text cleaning ─────────────────────────────────────────────────────────────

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


def load_texts(path: str) -> list[str]:
    df = pd.read_parquet(path)
    texts = df["html_unwrapped"].apply(strip_html).tolist()
    texts = [t for t in texts if len(t) >= MIN_TEXT_LEN]
    print(f"Loaded {len(texts)} texts (min length {MIN_TEXT_LEN})")
    return texts


# ── Fine-tuning ───────────────────────────────────────────────────────────────

def finetune(model_name: str, max_seq_length: int, batch_size: int, texts: list[str]):
    print(f"\n{'='*60}")
    print(f"Fine-tuning: {model_name}")
    print(f"  max_seq_length: {max_seq_length}  batch_size: {batch_size}")
    print(f"{'='*60}")

    safe_name = model_name.replace("/", "_")
    output_dir = os.path.join(BASE_DIR, f"tsdae_{safe_name}")

    if os.path.exists(output_dir):
        print(f"Already exists, skipping: {output_dir}")
        return output_dir

    word_embedding = models.Transformer(model_name, max_seq_length=max_seq_length)
    pooling = models.Pooling(
        word_embedding.get_word_embedding_dimension(),
        pooling_mode="cls",
    )
    model = SentenceTransformer(modules=[word_embedding, pooling])

    train_dataset = DenoisingAutoEncoderDataset(texts)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    loss = DenoisingAutoEncoderLoss(
        model,
        decoder_name_or_path=model_name,
        tie_encoder_decoder=True,
    )

    print(f"  Training samples: {len(texts)}")
    print(f"  Epochs:           {EPOCHS}")
    print(f"  Output:           {output_dir}")

    model.fit(
        train_objectives=[(train_dataloader, loss)],
        epochs=EPOCHS,
        weight_decay=0,
        scheduler="constantlr",
        optimizer_params={"lr": 3e-5},
        show_progress_bar=True,
        output_path=output_dir,
    )

    print(f"Saved to: {output_dir}")
    return output_dir


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    texts = load_texts(INPUT_FILE)

    for model_name, max_seq_length, batch_size in MODELS:
        try:
            finetune(model_name, max_seq_length, batch_size, texts)
        except Exception as e:
            print(f"\nERROR fine-tuning {model_name}: {e}")
            print("Skipping this model.")

    print("\nAll models processed.")
    print("Next step: run berttopic_new_models.py")
