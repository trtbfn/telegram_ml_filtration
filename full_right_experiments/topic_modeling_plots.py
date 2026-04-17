"""
S³ topic modeling — graphics generation.

Reads artifacts produced by topic_modeling_run.py and saves all plots.
No GPU or heavy model needed — runs purely from saved files.

Inputs (produced by topic_modeling_run.py)
------------------------------------------
embeddings_giga_full.npy   sentence embeddings
doc_topic_matrix.npy       (n_docs, n_topics) score matrix
topics_words.csv           word importance per topic

Outputs
-------
plots_s3_full/
  topic_sizes.png           bar chart: doc count per topic
  topic_words_T{n}.png      word importance bar chart per topic  (10 files)
  umap_topics.png           2-D UMAP scatter coloured by dominant topic
  topic_heatmap.png         score matrix for first 500 docs

Run
---
    python topic_modeling_plots.py
"""

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "plots_s3_full")

EMB_PATH       = os.path.join(BASE_DIR, "embeddings_giga_full.npy")
DOC_TOPIC_PATH = os.path.join(BASE_DIR, "doc_topic_matrix.npy")
TOPICS_CSV     = os.path.join(BASE_DIR, "topics_words.csv")


# ── Load artifacts ────────────────────────────────────────────────────────────

def load_artifacts() -> tuple[np.ndarray, np.ndarray, dict[int, list[tuple[str, float]]]]:
    print("Loading artifacts...")
    emb       = np.load(EMB_PATH)
    doc_topic = np.load(DOC_TOPIC_PATH)

    words_df  = pd.read_csv(TOPICS_CSV)
    # topic_words[tid] = [(word, score), ...]  sorted by rank
    topic_words: dict[int, list[tuple[str, float]]] = {}
    for tid, grp in words_df.sort_values("rank").groupby("topic_id"):
        topic_words[int(tid)] = list(zip(grp["word"], grp["score"]))

    n_topics = doc_topic.shape[1]
    print(f"  embeddings:  {emb.shape}")
    print(f"  doc_topic:   {doc_topic.shape}")
    print(f"  topics:      {len(topic_words)} topics, {len(words_df)} words total")
    return emb, doc_topic, topic_words, n_topics


def topic_label(topic_words: dict, tid: int, top_k: int = 4) -> str:
    words = [w for w, _ in topic_words[tid][:top_k]]
    return f"T{tid}: {', '.join(words)}"


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_topic_sizes(doc_topic: np.ndarray, topic_words: dict, n_topics: int):
    dominant = doc_topic.argmax(axis=1)
    counts   = np.bincount(dominant, minlength=n_topics)
    labels   = [topic_label(topic_words, tid) for tid in range(n_topics)]

    order = np.argsort(counts)
    fig, ax = plt.subplots(figsize=(14, 7))
    bars = ax.barh([labels[i] for i in order], counts[order], color="steelblue")
    ax.bar_label(bars, fmt="%d", padding=3, fontsize=9)
    ax.set_xlabel("Number of dominant documents")
    ax.set_title(f"S³ topic sizes — full dataset (n={len(dominant)})")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "topic_sizes.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_topic_word_charts(topic_words: dict, top_k: int = 15):
    for tid, word_list in topic_words.items():
        wl     = word_list[:top_k]
        words  = [w for w, _ in reversed(wl)]
        scores = [s for _, s in reversed(wl)]
        colors = ["tomato" if s < 0 else "steelblue" for s in scores]

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(words, scores, color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"Topic {tid} — word importance (axial)")
        ax.set_xlabel("Score")
        plt.tight_layout()
        path = os.path.join(PLOTS_DIR, f"topic_words_T{tid:02d}.png")
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)
    print(f"  Saved per-topic word charts → plots_s3_full/topic_words_T*.png")


def plot_umap(emb: np.ndarray, doc_topic: np.ndarray, topic_words: dict, n_topics: int):
    try:
        import umap
    except ImportError:
        print("  umap-learn not installed — skipping (pip install umap-learn)")
        return

    print("  Computing UMAP projection...")
    xy = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1).fit_transform(emb)

    dominant = doc_topic.argmax(axis=1)
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(14, 10))
    for tid in range(n_topics):
        mask = dominant == tid
        ax.scatter(
            xy[mask, 0], xy[mask, 1],
            s=6, alpha=0.5,
            color=cmap(tid / n_topics),
            label=topic_label(topic_words, tid, top_k=3),
        )
    ax.legend(loc="upper right", fontsize=7, markerscale=3)
    ax.set_title("UMAP — documents coloured by dominant topic")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "umap_topics.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_topic_heatmap(doc_topic: np.ndarray, topic_words: dict, n_topics: int):
    labels = [topic_label(topic_words, tid, top_k=3) for tid in range(n_topics)]
    fig, ax = plt.subplots(figsize=(14, 5))
    im = ax.imshow(doc_topic[:500].T, aspect="auto", cmap="RdBu_r", interpolation="nearest")
    ax.set_yticks(range(n_topics))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Document index (first 500)")
    ax.set_title("S³ topic score matrix (first 500 docs)")
    fig.colorbar(im, ax=ax, label="Topic score")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "topic_heatmap.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs(PLOTS_DIR, exist_ok=True)

    emb, doc_topic, topic_words, n_topics = load_artifacts()

    print("\nGenerating plots...")
    plot_topic_sizes(doc_topic, topic_words, n_topics)
    plot_topic_word_charts(topic_words)
    plot_umap(emb, doc_topic, topic_words, n_topics)
    plot_topic_heatmap(doc_topic, topic_words, n_topics)

    print(f"\nDone. Plots in: {PLOTS_DIR}/")
