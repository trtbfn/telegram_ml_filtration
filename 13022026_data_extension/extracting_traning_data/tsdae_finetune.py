"""
TSDAE fine-tuning for domain adaptation.
Fine-tunes two Russian BERT models on unlabeled Telegram ML posts.

Models:
  - mlsa-iai-msu-lab/sci-rus-tiny
  - cointegrated/rubert-tiny2

Usage:
  python tsdae_finetune.py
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

MODELS = [
    "mlsa-iai-msu-lab/sci-rus-tiny",
    "cointegrated/rubert-tiny2",
]

TRAIN_BATCH_SIZE = 8
EPOCHS = 1
MAX_SEQ_LENGTH = 128
MIN_TEXT_LEN = 20  # skip very short posts (links only, etc.)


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
    # remove bare URLs
    text = re.sub(r"https?://\S+", "", text)
    # collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_texts(path: str) -> list[str]:
    df = pd.read_parquet(path)
    texts = df["html_unwrapped"].apply(strip_html).tolist()
    texts = [t for t in texts if len(t) >= MIN_TEXT_LEN]
    print(f"Loaded {len(texts)} texts (min length {MIN_TEXT_LEN})")
    return texts


# ── Fine-tuning ───────────────────────────────────────────────────────────────

def finetune(model_name: str, texts: list[str]):
    print(f"\n{'='*60}")
    print(f"Fine-tuning: {model_name}")
    print(f"{'='*60}")

    safe_name = model_name.replace("/", "_")
    output_dir = os.path.join(BASE_DIR, f"tsdae_{safe_name}")

    # Build sentence-transformers model from a plain HF transformer
    word_embedding = models.Transformer(model_name, max_seq_length=MAX_SEQ_LENGTH)
    pooling = models.Pooling(word_embedding.get_word_embedding_dimension(), pooling_mode="cls")
    model = SentenceTransformer(modules=[word_embedding, pooling])

    # TSDAE dataset: randomly deletes tokens to create noisy inputs
    train_dataset = DenoisingAutoEncoderDataset(texts)
    train_dataloader = DataLoader(train_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True)

    loss = DenoisingAutoEncoderLoss(
        model,
        decoder_name_or_path=model_name,
        tie_encoder_decoder=True,
    )

    print(f"  Training samples: {len(texts)}")
    print(f"  Batch size:       {TRAIN_BATCH_SIZE}")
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

    for model_name in MODELS:
        finetune(model_name, texts)

    print("\nAll models fine-tuned.")
    print("Next step: run berttopic_compare.py")
