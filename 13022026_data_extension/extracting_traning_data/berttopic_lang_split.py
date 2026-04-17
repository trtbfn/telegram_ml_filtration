"""
BERTopic with language detection and per-language stop words.

Improvements over berttopic_compare.py:
  1. Detects document language (ru / en / other) using langdetect
  2. Removes Russian and English stop words via NLTK
  3. Runs BERTopic separately for each language subset
  4. Saves per-language topic plots + combined summary

Usage:
  python berttopic_lang_split.py
"""

import os
import re
from html.parser import HTMLParser

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from langdetect import detect, LangDetectException
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer
import nltk

nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "traning_data.parquet")
PLOTS_DIR = os.path.join(BASE_DIR, "plots_lang_split")

EMBEDDING_MODEL = "cointegrated/rubert-tiny2"

N_TOPICS = 20
MIN_TOPIC_SIZE = 30
MIN_TEXT_LEN = 20
MIN_LANG_DOCS = 200   # skip language group if fewer docs than this

RU_STOPWORDS = list(stopwords.words("russian"))
EN_STOPWORDS = list(stopwords.words("english"))
COMBINED_STOPWORDS = list(set(RU_STOPWORDS + EN_STOPWORDS))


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


# ── Language detection ────────────────────────────────────────────────────────

def detect_lang(text: str) -> str:
    try:
        return detect(text)
    except LangDetectException:
        return "unknown"


def detect_languages(texts: list[str]) -> list[str]:
    print(f"\nDetecting language for {len(texts)} documents...")
    langs = []
    for i, t in enumerate(texts):
        if i % 5000 == 0 and i > 0:
            print(f"  {i}/{len(texts)}")
        langs.append(detect_lang(t))
    print(f"  Done.")
    return langs


# ── BERTopic run ──────────────────────────────────────────────────────────────

def run_bertopic(label: str, texts: list[str], stop_words: list[str]) -> tuple:
    print(f"\n{'='*60}")
    print(f"BERTopic: {label}  ({len(texts)} docs)")
    print(f"{'='*60}")

    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    vectorizer = CountVectorizer(
        ngram_range=(1, 2),
        stop_words=stop_words,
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

    print(f"\n{'─'*60}")
    for _, row in topic_info[topic_info["Topic"] != -1].iterrows():
        top_words = [w for w, _ in topic_model.get_topic(row["Topic"])[:10]]
        print(f"  [{row['Topic']:3d}] {row['Count']:5d} docs | {', '.join(top_words)}")

    return topic_model, topics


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
        topic_info = topic_model.get_topic_info()
        n = len(topic_info[topic_info["Topic"] != -1])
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
        topic_info = topic_model.get_topic_info()
        ti = topic_info[topic_info["Topic"] != -1].sort_values("Count", ascending=False).head(20)
        top_words_labels = [
            f"T{row['Topic']}: {', '.join([w for w, _ in topic_model.get_topic(row['Topic'])[:4]])}"
            for _, row in ti.iterrows()
        ]
        counts = ti["Count"].tolist()

        fig, ax = plt.subplots(figsize=(12, max(5, len(ti) * 0.5)))
        bars = ax.barh(top_words_labels[::-1], counts[::-1], color="steelblue")
        ax.bar_label(bars, fmt="%d", padding=3, fontsize=8)
        ax.set_xlabel("Number of documents")
        ax.set_title(f"Topic sizes — {label} (n={len(texts)})")
        plt.tight_layout()
        path = os.path.join(PLOTS_DIR, f"{label}_topic_sizes.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {path}")
    except Exception as e:
        print(f"  topic sizes chart failed: {e}")


# ── Language distribution chart ───────────────────────────────────────────────

def save_lang_dist(lang_counts: dict):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    labels = list(lang_counts.keys())
    counts = list(lang_counts.values())

    # Sort by count descending
    sorted_pairs = sorted(zip(counts, labels), reverse=True)
    counts, labels = zip(*sorted_pairs)

    fig, ax = plt.subplots(figsize=(10, max(4, len(labels) * 0.35)))
    bars = ax.barh(labels[::-1], counts[::-1], color="steelblue")
    ax.bar_label(bars, fmt="%d", padding=3, fontsize=8)
    ax.set_xlabel("Number of documents")
    ax.set_title("Language distribution of training data")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "language_distribution.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Load and clean
    df = pd.read_parquet(INPUT_FILE)
    print(f"Loaded {len(df)} posts")

    df["text_clean"] = df["html_unwrapped"].apply(strip_html)
    df = df[df["text_clean"].str.len() >= MIN_TEXT_LEN].reset_index(drop=True)
    print(f"After filtering short texts: {len(df)} posts")

    # Language detection
    lang_cache = os.path.join(BASE_DIR, "lang_cache.parquet")
    if os.path.exists(lang_cache):
        lang_df = pd.read_parquet(lang_cache)
        if len(lang_df) == len(df):
            print(f"Loaded language cache: {lang_cache}")
            df["lang"] = lang_df["lang"].values
        else:
            print("Cache size mismatch, re-detecting...")
            df["lang"] = detect_languages(df["text_clean"].tolist())
            df[["lang"]].to_parquet(lang_cache, index=False)
    else:
        df["lang"] = detect_languages(df["text_clean"].tolist())
        df[["lang"]].to_parquet(lang_cache, index=False)
        print(f"Language cache saved: {lang_cache}")

    # Language distribution
    lang_counts = df["lang"].value_counts().to_dict()
    print(f"\nLanguage distribution (top 10):")
    for lang, cnt in sorted(lang_counts.items(), key=lambda x: -x[1])[:10]:
        print(f"  {lang:6s}: {cnt:6d} ({cnt/len(df)*100:.1f}%)")

    print("\nSaving language distribution chart...")
    save_lang_dist(lang_counts)

    # Run BERTopic per language
    main_langs = {
        "ru": (RU_STOPWORDS, "Russian"),
        "en": (EN_STOPWORDS, "English"),
    }

    for lang_code, (stop_words, lang_name) in main_langs.items():
        mask = df["lang"] == lang_code
        subset = df[mask]["text_clean"].tolist()

        if len(subset) < MIN_LANG_DOCS:
            print(f"\nSkipping {lang_name}: only {len(subset)} docs (min {MIN_LANG_DOCS})")
            continue

        label = f"{lang_code}_stopwords"
        topic_model, topics = run_bertopic(label, subset, stop_words)

        print(f"\nSaving plots for {label}...")
        save_plots(label, topic_model, subset)

    # Also run on full corpus with combined stopwords for comparison
    print(f"\n{'='*60}")
    print("Running on FULL corpus with combined (ru+en) stop words")
    all_texts = df["text_clean"].tolist()
    label = "all_combined_stopwords"
    topic_model, topics = run_bertopic(label, all_texts, COMBINED_STOPWORDS)
    df["topic"] = topics

    print(f"\nSaving plots for {label}...")
    save_plots(label, topic_model, all_texts)

    out_path = os.path.join(BASE_DIR, "traning_data_topics.parquet")
    df.to_parquet(out_path, index=False)
    print(f"\nData with topic assignments saved: {out_path}")
    print(f"\nAll plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
