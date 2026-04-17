"""
BERTopic comparison — new larger embedding models.

Models tested (original only — TSDAE not compatible with these architectures):
  - Alibaba-NLP/gte-multilingual-base  (XLM-R based, custom code)
  - deepvk/USER2-base                  (ModernBERT based)
  - Snowflake/snowflake-arctic-embed-m-v2.0 (custom code)

Improvements vs previous runs:
  - Full post text (no 128-token truncation — models support 512+ tokens)
  - Russian + English stop words removed from c-TF-IDF

Usage:
  python berttopic_new_models.py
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
import nltk

nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "traning_data.parquet")
PLOTS_DIR = os.path.join(BASE_DIR, "plots_new_models")

# Models — original only (TSDAE not compatible with these architectures)
# GTE needs trust_remote_code=True; USER2-base (ModernBERT) and user-bge-m3 do not.
MODELS = {
    "gte-multilingual":   ("Alibaba-NLP/gte-multilingual-base",        True),
    "user2-base":         ("deepvk/USER2-base",                         False),
    "user-bge-m3":        ("deepvk/USER-bge-m3",                        False),
}

N_TOPICS = 20
MIN_TOPIC_SIZE = 30
MIN_TEXT_LEN = 20

RU_SW = list(stopwords.words("russian"))
EN_SW = list(stopwords.words("english"))
STOP_WORDS = list(set(RU_SW + EN_SW))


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


# ── BERTopic run ──────────────────────────────────────────────────────────────

def run_bertopic(label: str, model_path: str, trust_remote_code: bool, texts: list[str]):
    print(f"\n{'='*60}")
    print(f"BERTopic: {label}")
    print(f"  Model: {model_path}  (trust_remote_code={trust_remote_code})")
    print(f"{'='*60}")

    embedding_model = SentenceTransformer(model_path, trust_remote_code=trust_remote_code)

    vectorizer = CountVectorizer(
        ngram_range=(1, 2),
        stop_words=STOP_WORDS,
    )

    topic_model = BERTopic(
        embedding_model=embedding_model,
        vectorizer_model=vectorizer,
        nr_topics=N_TOPICS,
        min_topic_size=MIN_TOPIC_SIZE,
        verbose=True,
    )

    topics, probs = topic_model.fit_transform(texts)
    topic_info = topic_model.get_topic_info()
    n_topics = len(topic_info[topic_info["Topic"] != -1])
    n_outliers = (np.array(topics) == -1).sum()

    print(f"\nFound {n_topics} topics, {n_outliers} outliers ({n_outliers/len(texts)*100:.1f}%)")

    rows = []
    for _, row in topic_info[topic_info["Topic"] != -1].iterrows():
        top_words = [w for w, _ in topic_model.get_topic(row["Topic"])[:10]]
        print(f"  [{row['Topic']:3d}] {row['Count']:5d} docs | {', '.join(top_words)}")
        rows.append({
            "model": label,
            "topic_id": row["Topic"],
            "count": row["Count"],
            "top_words": ", ".join(top_words),
        })

    return pd.DataFrame(rows), topic_model, topics


# ── Plots ─────────────────────────────────────────────────────────────────────

def save_plots(label: str, topic_model: BERTopic, texts: list[str]):
    os.makedirs(PLOTS_DIR, exist_ok=True)

    try:
        fig = topic_model.visualize_topics()
        path = os.path.join(PLOTS_DIR, f"{label}_intertopic_map.html")
        fig.write_html(path)
        print(f"  Saved: {path}")
    except Exception as e:
        print(f"  visualize_topics failed: {e}")

    try:
        n = len(topic_model.get_topic_info()[topic_model.get_topic_info()["Topic"] != -1])
        fig = topic_model.visualize_barchart(top_n_topics=min(n, 20), n_words=8)
        path = os.path.join(PLOTS_DIR, f"{label}_barchart.html")
        fig.write_html(path)
        print(f"  Saved: {path}")
    except Exception as e:
        print(f"  visualize_barchart failed: {e}")

    try:
        fig = topic_model.visualize_heatmap()
        path = os.path.join(PLOTS_DIR, f"{label}_heatmap.html")
        fig.write_html(path)
        print(f"  Saved: {path}")
    except Exception as e:
        print(f"  visualize_heatmap failed: {e}")

    try:
        ti = (topic_model.get_topic_info()
              .pipe(lambda df: df[df["Topic"] != -1])
              .sort_values("Count", ascending=False)
              .head(20))
        labels = [
            f"T{row['Topic']}: {', '.join([w for w, _ in topic_model.get_topic(row['Topic'])[:4]])}"
            for _, row in ti.iterrows()
        ]
        counts = ti["Count"].tolist()

        fig, ax = plt.subplots(figsize=(14, max(5, len(ti) * 0.5)))
        bars = ax.barh(labels[::-1], counts[::-1], color="steelblue")
        ax.bar_label(bars, fmt="%d", padding=3, fontsize=8)
        ax.set_xlabel("Number of documents")
        ax.set_title(f"Topic sizes — {label}\n(n={len(texts)}, stop words removed)")
        plt.tight_layout()
        path = os.path.join(PLOTS_DIR, f"{label}_topic_sizes.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {path}")
    except Exception as e:
        print(f"  topic sizes chart failed: {e}")


def save_comparison_plot(results: dict):
    if not results:
        return
    os.makedirs(PLOTS_DIR, exist_ok=True)

    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(8 * n, 10))
    if n == 1:
        axes = [axes]

    for ax, (label, df) in zip(axes, results.items()):
        top = df.sort_values("count", ascending=False).head(20)
        short_labels = [
            f"T{row['topic_id']}: {', '.join(row['top_words'].split(', ')[:3])}"
            for _, row in top.iterrows()
        ]
        bars = ax.barh(short_labels[::-1], top["count"].tolist()[::-1], color="steelblue")
        ax.bar_label(bars, fmt="%d", padding=2, fontsize=7)
        ax.set_title(label, fontsize=9, fontweight="bold")
        ax.set_xlabel("Docs")
        ax.tick_params(axis="y", labelsize=7)

    fig.suptitle("BERTopic comparison — new models (stop words removed)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "comparison_new_models.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nComparison chart saved: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs(PLOTS_DIR, exist_ok=True)

    df = pd.read_parquet(INPUT_FILE)
    print(f"Loaded {len(df)} posts")

    df["text_clean"] = df["html_unwrapped"].apply(strip_html)
    df = df[df["text_clean"].str.len() >= MIN_TEXT_LEN].reset_index(drop=True)
    texts = df["text_clean"].tolist()
    print(f"After filtering: {len(texts)} posts")

    results = {}

    for label, (model_path, trust_remote_code) in MODELS.items():
        try:
            df_res, topic_model, topics = run_bertopic(label, model_path, trust_remote_code, texts)
            results[label] = df_res

            print(f"\nSaving plots for {label}...")
            save_plots(label, topic_model, texts)
        except Exception as e:
            print(f"\nERROR running {label}: {e}")

    if results:
        all_df = pd.concat(results.values(), ignore_index=True)
        out_csv = os.path.join(BASE_DIR, "topic_comparison_new_models.csv")
        all_df.to_csv(out_csv, index=False, encoding="utf-8")
        print(f"\nComparison CSV: {out_csv}")

        save_comparison_plot(results)

    print(f"\nDone. Plots in: {PLOTS_DIR}")
