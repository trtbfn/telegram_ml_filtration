"""
BERTopic on auto-labeled TLDR posts.

The input contains ~9922 posts labeled "tldr" by GLM-4.7-Flash.
Labels are noisy: some are true TLDRs, some are false positives.
BERTopic helps understand what topics exist and spot FP clusters.

Usage:
  python berttopic_tldr.py
"""

import os
import re
from html.parser import HTMLParser

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "auto_labeled_data_tldr.parquet")
PLOTS_DIR = os.path.join(BASE_DIR, "plots_tldr")

EMBEDDING_MODEL = "cointegrated/rubert-tiny2"
N_TOPICS = 20
MIN_TOPIC_SIZE = 30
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


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Load data
    df = pd.read_parquet(INPUT_FILE)
    print(f"Loaded {len(df)} posts (all labeled 'tldr')")

    df["text_clean"] = df["html_unwrapped"].apply(strip_html)
    df = df[df["text_clean"].str.len() >= MIN_TEXT_LEN].reset_index(drop=True)
    print(f"After filtering short texts: {len(df)} posts")

    texts = df["text_clean"].tolist()

    # Fit BERTopic
    print(f"\nEmbedding model: {EMBEDDING_MODEL}")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    vectorizer = CountVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95)

    topic_model = BERTopic(
        embedding_model=embedding_model,
        vectorizer_model=vectorizer,
        nr_topics=N_TOPICS,
        min_topic_size=MIN_TOPIC_SIZE,
        verbose=True,
    )

    topics, probs = topic_model.fit_transform(texts)
    df["topic"] = topics

    topic_info = topic_model.get_topic_info()
    n_topics = len(topic_info[topic_info["Topic"] != -1])
    n_outliers = (np.array(topics) == -1).sum()
    print(f"\nFound {n_topics} topics, {n_outliers} outliers ({n_outliers/len(texts)*100:.1f}%)")

    # ── Print topics ──────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("TOPICS IN TLDR-LABELED POSTS")
    print(f"{'='*70}")
    for _, row in topic_info[topic_info["Topic"] != -1].iterrows():
        top_words = [w for w, _ in topic_model.get_topic(row["Topic"])[:10]]
        print(f"  [{row['Topic']:3d}] {row['Count']:5d} docs | {', '.join(top_words)}")

    # ── Save topic assignments ────────────────────────────────────────────────
    out_parquet = os.path.join(BASE_DIR, "auto_labeled_data_tldr_topics.parquet")
    df.to_parquet(out_parquet, index=False)
    print(f"\nData with topic assignments saved: {out_parquet}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("\nSaving plots...")

    # 1. Intertopic distance map (HTML)
    try:
        fig = topic_model.visualize_topics()
        path = os.path.join(PLOTS_DIR, "tldr_intertopic_map.html")
        fig.write_html(path)
        print(f"  Saved: {path}")
    except Exception as e:
        print(f"  visualize_topics failed: {e}")

    # 2. Top words barchart (HTML)
    try:
        fig = topic_model.visualize_barchart(top_n_topics=min(n_topics, 20), n_words=8)
        path = os.path.join(PLOTS_DIR, "tldr_barchart.html")
        fig.write_html(path)
        print(f"  Saved: {path}")
    except Exception as e:
        print(f"  visualize_barchart failed: {e}")

    # 3. Heatmap (HTML)
    try:
        fig = topic_model.visualize_heatmap()
        path = os.path.join(PLOTS_DIR, "tldr_heatmap.html")
        fig.write_html(path)
        print(f"  Saved: {path}")
    except Exception as e:
        print(f"  visualize_heatmap failed: {e}")

    # 4. Topic sizes bar chart (PNG)
    try:
        ti = topic_info[topic_info["Topic"] != -1].sort_values("Count", ascending=False).head(20)
        top_words_labels = [
            f"T{row['Topic']}: {', '.join([w for w, _ in topic_model.get_topic(row['Topic'])[:4]])}"
            for _, row in ti.iterrows()
        ]
        counts = ti["Count"].tolist()

        fig, ax = plt.subplots(figsize=(12, 7))
        bars = ax.barh(top_words_labels[::-1], counts[::-1], color="steelblue")
        ax.bar_label(bars, fmt="%d", padding=3, fontsize=8)
        ax.set_xlabel("Number of documents")
        ax.set_title(f"Topic sizes in TLDR-labeled posts (n={len(texts)})\nModel: {EMBEDDING_MODEL}")
        plt.tight_layout()
        path = os.path.join(PLOTS_DIR, "tldr_topic_sizes.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {path}")
    except Exception as e:
        print(f"  topic sizes chart failed: {e}")

    # 5. Docs per channel per topic (to spot FP patterns)
    try:
        topic_channel = (
            df[df["topic"] != -1]
            .groupby(["topic", "channel"])
            .size()
            .reset_index(name="count")
        )
        # Top 5 channels per topic
        top_channels = (
            topic_channel
            .sort_values("count", ascending=False)
            .groupby("topic")
            .head(3)
            .sort_values(["topic", "count"], ascending=[True, False])
        )
        csv_path = os.path.join(PLOTS_DIR, "tldr_topic_channels.csv")
        top_channels.to_csv(csv_path, index=False, encoding="utf-8")
        print(f"  Saved: {csv_path}")
    except Exception as e:
        print(f"  channel breakdown failed: {e}")

    print(f"\nAll plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
