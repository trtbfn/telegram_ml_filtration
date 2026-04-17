"""
BERTopic comparison: original vs TSDAE fine-tuned models.

Runs BERTopic with 4 embedding models and compares discovered topics:
  - mlsa-iai-msu-lab/sci-rus-tiny  (original)
  - mlsa-iai-msu-lab/sci-rus-tiny  (TSDAE fine-tuned)
  - cointegrated/rubert-tiny2      (original)
  - cointegrated/rubert-tiny2      (TSDAE fine-tuned)

Usage:
  python berttopic_compare.py
"""

import os
import re
from html.parser import HTMLParser

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "traning_data.parquet")

MODELS = {
    "sci-rus-tiny_original":   "mlsa-iai-msu-lab/sci-rus-tiny",
    "sci-rus-tiny_tsdae":      os.path.join(BASE_DIR, "tsdae_mlsa-iai-msu-lab_sci-rus-tiny"),
    "rubert-tiny2_original":   "cointegrated/rubert-tiny2",
    "rubert-tiny2_tsdae":      os.path.join(BASE_DIR, "tsdae_cointegrated_rubert-tiny2"),
}

N_TOPICS = 20          # target number of topics (approximate, BERTopic auto-adjusts)
MIN_TOPIC_SIZE = 30    # minimum docs per topic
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
    print(f"Loaded {len(texts)} texts")
    return texts


# ── BERTopic run ──────────────────────────────────────────────────────────────

def run_bertopic(label: str, model_path: str, texts: list[str]) -> pd.DataFrame:
    print(f"\n{'='*60}")
    print(f"Running BERTopic: {label}")
    print(f"  Model: {model_path}")
    print(f"{'='*60}")

    embedding_model = SentenceTransformer(model_path)

    # Vectorizer: Russian + English stopwords, unigrams + bigrams
    vectorizer = CountVectorizer(ngram_range=(1, 2))

    topic_model = BERTopic(
        embedding_model=embedding_model,
        vectorizer_model=vectorizer,
        nr_topics=N_TOPICS,
        min_topic_size=MIN_TOPIC_SIZE,
        verbose=True,
    )

    topics, probs = topic_model.fit_transform(texts)

    topic_info = topic_model.get_topic_info()
    print(f"\nFound {len(topic_info) - 1} topics (excl. outlier topic -1)")
    print(f"Outliers (-1): {(np.array(topics) == -1).sum()} docs")

    # Save model
    output_path = os.path.join(BASE_DIR, f"bertopic_{label}")
    topic_model.save(output_path, serialization="safetensors", save_ctfidf=True, save_embedding_model=False)
    print(f"Model saved: {output_path}")

    # Build results dataframe
    rows = []
    for _, row in topic_info.iterrows():
        topic_id = row["Topic"]
        if topic_id == -1:
            continue
        top_words = [w for w, _ in topic_model.get_topic(topic_id)[:10]]
        rows.append({
            "model": label,
            "topic_id": topic_id,
            "count": row["Count"],
            "top_words": ", ".join(top_words),
        })

    return pd.DataFrame(rows), topic_model


# ── Visualizations ────────────────────────────────────────────────────────────

def save_bertopic_plots(label: str, topic_model: BERTopic, texts: list[str], topics: list[int]):
    vis_dir = os.path.join(BASE_DIR, "plots")
    os.makedirs(vis_dir, exist_ok=True)

    # 1. Intertopic distance map (interactive HTML)
    try:
        fig = topic_model.visualize_topics()
        path = os.path.join(vis_dir, f"{label}_intertopic_map.html")
        fig.write_html(path)
        print(f"  Saved: {path}")
    except Exception as e:
        print(f"  visualize_topics failed: {e}")

    # 2. Top words barchart (interactive HTML)
    try:
        fig = topic_model.visualize_barchart(top_n_topics=16, n_words=8)
        path = os.path.join(vis_dir, f"{label}_barchart.html")
        fig.write_html(path)
        print(f"  Saved: {path}")
    except Exception as e:
        print(f"  visualize_barchart failed: {e}")

    # 3. Topic similarity heatmap (interactive HTML)
    try:
        fig = topic_model.visualize_heatmap()
        path = os.path.join(vis_dir, f"{label}_heatmap.html")
        fig.write_html(path)
        print(f"  Saved: {path}")
    except Exception as e:
        print(f"  visualize_heatmap failed: {e}")

    # 4. Static topic size bar chart (PNG)
    try:
        topic_info = topic_model.get_topic_info()
        topic_info = topic_info[topic_info["Topic"] != -1].sort_values("Count", ascending=False).head(20)
        labels = [f"T{row['Topic']}: {row['Name'][:30]}" for _, row in topic_info.iterrows()]
        counts = topic_info["Count"].tolist()

        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.barh(labels[::-1], counts[::-1], color="steelblue")
        ax.bar_label(bars, fmt="%d", padding=3, fontsize=8)
        ax.set_xlabel("Number of documents")
        ax.set_title(f"Topic sizes — {label}")
        plt.tight_layout()
        path = os.path.join(vis_dir, f"{label}_topic_sizes.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {path}")
    except Exception as e:
        print(f"  topic sizes chart failed: {e}")


def save_comparison_plot(results: dict[str, pd.DataFrame]):
    """Side-by-side bar charts for all models."""
    vis_dir = os.path.join(BASE_DIR, "plots")
    os.makedirs(vis_dir, exist_ok=True)

    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 10))
    if n == 1:
        axes = [axes]

    for ax, (label, df) in zip(axes, results.items()):
        top = df.sort_values("count", ascending=False).head(20)
        short_labels = [f"T{row['topic_id']}: {', '.join(row['top_words'].split(', ')[:3])}"
                        for _, row in top.iterrows()]
        bars = ax.barh(short_labels[::-1], top["count"].tolist()[::-1], color="steelblue")
        ax.bar_label(bars, fmt="%d", padding=2, fontsize=7)
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.set_xlabel("Docs")
        ax.tick_params(axis="y", labelsize=7)

    fig.suptitle("BERTopic: model comparison (top 20 topics)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(vis_dir, "comparison_all_models.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nComparison chart saved: {path}")


# ── Comparison report ─────────────────────────────────────────────────────────

def print_comparison(results: dict[str, pd.DataFrame]):
    print(f"\n\n{'='*70}")
    print("TOPIC COMPARISON")
    print(f"{'='*70}")

    for label, df in results.items():
        print(f"\n--- {label} ({len(df)} topics) ---")
        for _, row in df.head(20).iterrows():
            print(f"  [{row['topic_id']:3d}] {row['count']:5d} docs | {row['top_words']}")


def save_comparison(results: dict[str, pd.DataFrame]):
    all_df = pd.concat(results.values(), ignore_index=True)
    out_path = os.path.join(BASE_DIR, "topic_comparison.parquet")
    all_df.to_parquet(out_path, index=False)
    print(f"\nComparison saved: {out_path}")

    csv_path = os.path.join(BASE_DIR, "topic_comparison.csv")
    all_df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"Comparison CSV:   {csv_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    texts = load_texts(INPUT_FILE)

    results = {}
    for label, model_path in MODELS.items():
        # Skip fine-tuned models if not yet trained
        if not os.path.exists(model_path) and "/" not in model_path:
            print(f"\nSkipping {label}: path not found ({model_path})")
            print("Run tsdae_finetune.py first.")
            continue
        df, topic_model = run_bertopic(label, model_path, texts)
        results[label] = df

        print(f"\nSaving plots for {label}...")
        topics = topic_model.topics_
        save_bertopic_plots(label, topic_model, texts, topics)

    if results:
        print_comparison(results)
        save_comparison(results)
        save_comparison_plot(results)
        print("\nDone. All plots saved to plots/ folder.")
