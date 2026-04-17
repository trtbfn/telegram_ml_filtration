"""
S³ (Semantic Signal Separation) topic modeling with Giga-Embeddings-instruct.

Compares:
  1. ai-sage/Giga-Embeddings-instruct  (original)
  2. ai-sage/Giga-Embeddings-instruct  (DoRA fine-tuned via dora_finetune_giga.py)

Embeddings are cached to .npy files so re-runs skip re-encoding.

Usage:
  # Run original only (no DoRA model needed):
  python s3_giga.py

  # Run both (after dora_finetune_giga.py completes):
  python s3_giga.py
"""

import os
import re
from html.parser import HTMLParser

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer, models
from turftopic import SemanticSignalSeparation

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "traning_data.parquet")
PLOTS_DIR  = os.path.join(BASE_DIR, "plots_s3_giga")
DORA_DIR   = os.path.join(BASE_DIR, "dora_giga_embeddings")

MODEL_NAME   = "ai-sage/Giga-Embeddings-instruct"
N_COMPONENTS = 10
BATCH_SIZE   = 16   # 3B model — keep moderate
MIN_TEXT_LEN = 20
MAX_DOCS      = 5_000  # for original model (cached)
MAX_DOCS_DORA = 2_000  # for DoRA model (slower encoder without fp16 optim)

EMB_ORIG_PATH = os.path.join(BASE_DIR, "embeddings_giga_original.npy")
EMB_DORA_PATH = os.path.join(BASE_DIR, "embeddings_giga_dora.npy")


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


# ── Embedding ─────────────────────────────────────────────────────────────────

def get_embeddings(cache_path: str, encoder: SentenceTransformer, texts: list[str]) -> np.ndarray:
    """Load from cache if available, otherwise encode with the provided model."""
    if os.path.exists(cache_path):
        print(f"  Loading cached embeddings from {os.path.basename(cache_path)}")
        return np.load(cache_path)

    print("  Encoding texts...")
    emb = encoder.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    np.save(cache_path, emb)
    print(f"  Saved embeddings → {os.path.basename(cache_path)}")
    return emb


def load_original() -> SentenceTransformer:
    print(f"  Loading {MODEL_NAME} (original)...")
    return SentenceTransformer(MODEL_NAME, trust_remote_code=True)


def load_dora() -> SentenceTransformer:
    import torch as _torch
    from peft import PeftModel
    print(f"  Loading {MODEL_NAME} + DoRA adapters from {DORA_DIR}...")
    word_model = models.Transformer(MODEL_NAME, max_seq_length=512,
                                    model_args={"trust_remote_code": True,
                                                "torch_dtype": _torch.float16},
                                    tokenizer_args={"trust_remote_code": True},
                                    config_args={"trust_remote_code": True})
    pooling    = models.Pooling(
        word_model.get_word_embedding_dimension(),
        pooling_mode="weightedmean",
    )
    st = SentenceTransformer(modules=[word_model, pooling])
    st[0].auto_model = PeftModel.from_pretrained(st[0].auto_model, DORA_DIR)
    return st


# ── S³ run ────────────────────────────────────────────────────────────────────

def run_s3(
    label: str,
    embeddings: np.ndarray,
    texts: list[str],
    encoder: SentenceTransformer,
) -> tuple[SemanticSignalSeparation, np.ndarray]:
    """Fit S³ and return (model, doc_topic_matrix).

    doc_topic_matrix is pre-computed so callers don't need to call
    model.transform() again (which would re-encode all texts).
    """
    print(f"\n{'='*60}")
    print(f"S³: {label}")
    print(f"  docs={len(texts)}, embedding_dim={embeddings.shape[1]}, n_components={N_COMPONENTS}")
    print(f"{'='*60}")

    s3_model = SemanticSignalSeparation(
        n_components=N_COMPONENTS,
        feature_importance="axial",
        encoder=encoder,   # must match embedding space (2048-dim Giga)
        random_state=42,
    )
    doc_topic = s3_model.fit_transform(texts, embeddings=embeddings)

    print("\nTopics (top-10 words each):")
    for topic_id, word_list in s3_model.get_topics(top_k=10):
        words = [w for w, _ in word_list]
        print(f"  [T{topic_id:2d}] {', '.join(words)}")

    return s3_model, doc_topic


# ── Plots ─────────────────────────────────────────────────────────────────────

def save_topic_sizes(
    label: str,
    model: SemanticSignalSeparation,
    doc_topic: np.ndarray,
    texts: list[str],
):
    os.makedirs(PLOTS_DIR, exist_ok=True)

    try:
        dominant = doc_topic.argmax(axis=1)
        counts   = np.bincount(dominant, minlength=N_COMPONENTS)

        topics = model.get_topics(top_k=4)
        labels = [f"T{tid}: {', '.join(w for w, _ in wlist)}" for tid, wlist in topics]

        order = np.argsort(counts)
        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.barh([labels[i] for i in order], counts[order], color="steelblue")
        ax.bar_label(bars, fmt="%d", padding=3, fontsize=8)
        ax.set_xlabel("Number of dominant documents")
        ax.set_title(f"S³ topic sizes — {label} (n={len(texts)})")
        plt.tight_layout()

        path = os.path.join(PLOTS_DIR, f"{label}_topic_sizes.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {path}")
    except Exception as e:
        print(f"  topic sizes plot failed: {e}")


def save_comparison(
    results: dict[str, SemanticSignalSeparation],
    doc_topics: dict[str, np.ndarray],
    texts: list[str],
):
    if len(results) < 2:
        return
    os.makedirs(PLOTS_DIR, exist_ok=True)

    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(10 * n, 8))
    if n == 1:
        axes = [axes]

    for ax, (label, model) in zip(axes, results.items()):
        try:
            doc_topic = doc_topics[label]
            dominant  = doc_topic.argmax(axis=1)
            counts    = np.bincount(dominant, minlength=N_COMPONENTS)
            topics    = model.get_topics(top_k=3)
            lbls      = [f"T{tid}: {', '.join(w for w, _ in wlist)}" for tid, wlist in topics]
            order     = np.argsort(counts)

            bars = ax.barh([lbls[i] for i in order], counts[order], color="steelblue")
            ax.bar_label(bars, fmt="%d", padding=2, fontsize=7)
            ax.set_title(label, fontweight="bold")
            ax.set_xlabel("Docs")
            ax.tick_params(axis="y", labelsize=7)
        except Exception as e:
            ax.set_title(f"{label} (error: {e})")

    fig.suptitle("S³ comparison: original vs DoRA fine-tuned Giga-Embeddings", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "comparison_s3.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nComparison chart saved: {path}")


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import torch
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Load and clean texts
    df = pd.read_parquet(INPUT_FILE)
    df["text_clean"] = df["html_unwrapped"].apply(strip_html)
    df = df[df["text_clean"].str.len() >= MIN_TEXT_LEN].reset_index(drop=True)
    texts = df["text_clean"].tolist()
    if MAX_DOCS and len(texts) > MAX_DOCS:
        import random; random.seed(42); random.shuffle(texts)
        texts = texts[:MAX_DOCS]
    print(f"Loaded {len(df)} posts after filtering → using {len(texts)} for S³")

    results   = {}
    doc_topics = {}

    # ── Original model ─────────────────────────────────────────────────────────
    print("\n── Original Giga-Embeddings-instruct ──")
    encoder_orig = load_original()
    emb_orig = get_embeddings(EMB_ORIG_PATH, encoder_orig, texts)
    model_orig, dt_orig = run_s3("giga_original", emb_orig, texts, encoder=encoder_orig)
    del encoder_orig; torch.cuda.empty_cache()
    save_topic_sizes("giga_original", model_orig, dt_orig, texts)
    results["giga_original"]    = model_orig
    doc_topics["giga_original"] = dt_orig

    # ── DoRA fine-tuned model (if available) ───────────────────────────────────
    if os.path.exists(DORA_DIR):
        print("\n── DoRA fine-tuned Giga-Embeddings ──")
        # Use a smaller subset for the slower DoRA encoder; slice deterministically
        texts_dora = texts[:MAX_DOCS_DORA]
        encoder_dora = load_dora()
        emb_dora = get_embeddings(EMB_DORA_PATH, encoder_dora, texts_dora)
        model_dora, dt_dora = run_s3("giga_dora", emb_dora, texts_dora, encoder=encoder_dora)
        del encoder_dora; torch.cuda.empty_cache()
        save_topic_sizes("giga_dora", model_dora, dt_dora, texts_dora)
        results["giga_dora"]    = model_dora
        doc_topics["giga_dora"] = dt_dora
    else:
        print(f"\nNo DoRA model found at {DORA_DIR}.")
        print("Run dora_finetune_giga.py first to enable the comparison.")

    if len(results) > 1:
        save_comparison(results, doc_topics, texts)

    print(f"\nDone. Plots in: {PLOTS_DIR}")
