"""
Deep topic analysis using Turftopic utilities + extended static plots.

Loads artifacts from topic_modeling_run.py and runs the full suite of
analysis tools:
  1. Topic tables              → topics_table.csv
  2. Representative documents  → representative_docs.csv
  3. Plotly figures            → HTML (topic_map, word_map)
  4. Topicwizard               → interactive web app (browser)
  5. Datamapplot               → datamapplot.html  (L2-normalised UMAP)
  6. Word importance barcharts → word_bars_T*.png  (per-topic)
  7. Channel–topic heatmap     → channel_topic_heatmap.png
  8. Temporal topic trends     → temporal_trends.png
  9. Score distributions       → score_distributions.png

Prerequisites
-------------
    pip install topic-wizard
    pip install "turftopic[datamapplot]" umap-learn scikit-learn

Run after topic_modeling_run.py has completed.
"""

import os
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")          # headless – no GUI window
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

S3_MODEL_PATH  = os.path.join(BASE_DIR, "s3_model.joblib")
TEXTS_PATH     = os.path.join(BASE_DIR, "texts_clean.txt")
EMB_PATH       = os.path.join(BASE_DIR, "embeddings_giga_full.npy")
DOC_TOPIC_PATH = os.path.join(BASE_DIR, "doc_topic_matrix.npy")
ENCODER_PATH   = os.path.join(BASE_DIR, "qlora_giga_merged")
RESULTS_PATH   = os.path.join(BASE_DIR, "topic_modeling_results.parquet")

OUT_DIR = os.path.join(BASE_DIR, "topic_analysis_out")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _topic_labels(model, top_k: int = 4) -> dict[int, str]:
    """Short label strings, e.g. 'T3: llm, agent, tool, code'."""
    return {
        tid: f"T{tid}: {', '.join(w for w, _ in wlist[:top_k])}"
        for tid, wlist in model.get_topics(top_k=top_k)
    }


# ── Load artifacts ─────────────────────────────────────────────────────────────

def load_all():
    print("Loading artifacts...")

    # Pre-load the encoder so transformers_modules.qlora_giga_merged gets
    # registered in sys.modules before joblib tries to unpickle the S³ model.
    from sentence_transformers import SentenceTransformer
    print(f"  Registering encoder modules from {ENCODER_PATH}...")
    _enc = SentenceTransformer(ENCODER_PATH, trust_remote_code=True)

    model     = joblib.load(S3_MODEL_PATH)
    corpus    = open(TEXTS_PATH, encoding="utf-8").read().splitlines()
    emb       = np.load(EMB_PATH)
    doc_topic = np.load(DOC_TOPIC_PATH)

    del _enc   # free GPU memory — only needed it to register modules

    print(f"  model:     SemanticSignalSeparation  (n_components={model.n_components})")
    print(f"  corpus:    {len(corpus)} docs")
    print(f"  emb:       {emb.shape}")
    print(f"  doc_topic: {doc_topic.shape}")

    results = None
    if os.path.exists(RESULTS_PATH):
        results = pd.read_parquet(RESULTS_PATH)
        print(f"  results:   {results.shape}  ({list(results.columns[:8])} …)")
    else:
        print(f"  results:   NOT FOUND ({RESULTS_PATH})")

    return model, corpus, emb, doc_topic, results


# ── 1. Topic tables ────────────────────────────────────────────────────────────

def export_topic_tables(model, topic_data):
    print("\n── Topic tables ──")
    model.print_topics()

    path = os.path.join(OUT_DIR, "topics_table.csv")
    model.topics_df().to_csv(path, index=False)
    print(f"  Saved → {path}")


# ── 2. Representative documents ────────────────────────────────────────────────

def export_representative_docs(topic_data, top_k: int = 10):
    print("\n── Representative documents ──")
    frames = []
    for tid in topic_data.classes_:
        try:
            df = topic_data.representative_documents_df(tid)
            df.insert(0, "topic_id", tid)
            frames.append(df.head(top_k))
        except Exception as e:
            print(f"  topic {tid} failed: {e}")
    rep_df = pd.concat(frames, ignore_index=True)
    path = os.path.join(OUT_DIR, "representative_docs.csv")
    rep_df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  Saved (top {top_k} per topic) → {path}")


# ── 3. Plotly figures → HTML ───────────────────────────────────────────────────

def export_plotly_figures(topic_data):
    print("\n── Plotly figures ──")
    figures = {
        "topic_map": lambda: topic_data.figures.topic_map(),
        "word_map":  lambda: topic_data.figures.word_map(),
    }
    for name, fn in figures.items():
        try:
            fig = fn()
            path = os.path.join(OUT_DIR, f"{name}.html")
            fig.write_html(path)
            print(f"  Saved → {path}")
        except Exception as e:
            print(f"  {name} failed: {e}")


# ── 4. Topicwizard interactive app ─────────────────────────────────────────────

def launch_topicwizard(topic_data):
    print("\n── Topicwizard (Ctrl+C to stop) ──")
    try:
        topic_data.visualize_topicwizard()
    except ImportError:
        print("  Not installed — run: pip install topic-wizard")


# ── 5. Datamapplot (L2-normalised embeddings) ──────────────────────────────────

def export_datamapplot(model, emb, doc_topic):
    print("\n── Datamapplot ──")
    try:
        import umap
        from turftopic import build_datamapplot
        from sklearn.preprocessing import normalize
    except ImportError:
        print('  Missing — run: pip install umap-learn scikit-learn "turftopic[datamapplot]"')
        return

    # L2-normalise before UMAP → avoids spectral-init numerical issues with
    # high-dimensional embedding vectors (2048-dim GigaEmbeddings)
    print("  L2-normalising embeddings...")
    emb_normed = normalize(emb)

    print("  Computing UMAP 2-D projection...")
    coords = umap.UMAP(
        n_components=2, random_state=42,
        n_neighbors=15, min_dist=0.1,
        metric="cosine",            # cosine is natural for normalised vectors
    ).fit_transform(emb_normed)

    labels    = doc_topic.argmax(axis=1)
    top_words = [[w for w, _ in wlist[:5]] for _, wlist in model.get_topics(top_k=5)]

    fig = build_datamapplot(
        coordinates=coords,
        labels=labels,
        topic_names=model.topic_names,
        classes=np.arange(model.n_components),
        top_words=top_words,
        cluster_boundary_polygons=False,
    )
    path = os.path.join(OUT_DIR, "datamapplot.html")
    fig.save(path)
    print(f"  Saved → {path}")


# ── 6. Per-topic word importance barcharts ─────────────────────────────────────

def export_word_barcharts(model, top_k: int = 15):
    print("\n── Word importance barcharts ──")
    topics = list(model.get_topics(top_k=top_k))
    n = len(topics)
    ncols = 2
    nrows = (n + 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(14, nrows * 3.5))
    axes = axes.flatten()

    for ax, (tid, word_list) in zip(axes, topics):
        words  = [w for w, _ in word_list][::-1]
        scores = [s for _, s in word_list][::-1]
        colors = plt.cm.RdYlGn(
            [(s - min(scores)) / (max(scores) - min(scores) + 1e-9) for s in scores]
        )
        bars = ax.barh(words, scores, color=colors)
        ax.set_title(f"Topic {tid}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Importance score")
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
        ax.tick_params(axis="y", labelsize=9)

    # Hide unused axes
    for ax in axes[n:]:
        ax.set_visible(False)

    plt.suptitle("Top words per topic", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "word_barcharts.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


# ── 7. Channel–topic heatmap ───────────────────────────────────────────────────

def export_channel_topic_heatmap(results: pd.DataFrame, model):
    print("\n── Channel–topic heatmap ──")
    if results is None or "channel" not in results.columns:
        print("  Skipped — results parquet missing or no 'channel' column")
        return

    labels = _topic_labels(model, top_k=4)
    col_names = [labels[t] for t in sorted(labels)]

    # Count docs per (channel, dominant_topic)
    pivot = (
        results.groupby(["channel", "dominant_topic"])
               .size()
               .unstack(fill_value=0)
    )
    pivot.columns = [labels.get(c, str(c)) for c in pivot.columns]

    # Keep top-15 channels by total doc count
    top_channels = pivot.sum(axis=1).nlargest(15).index
    pivot = pivot.loc[top_channels]

    # Normalise per channel (row-wise %)
    pivot_pct = pivot.div(pivot.sum(axis=1), axis=0) * 100

    fig, axes = plt.subplots(1, 2, figsize=(20, 7))

    # Left: raw counts
    sns.heatmap(
        pivot, ax=axes[0], cmap="YlOrRd", annot=True, fmt="d",
        linewidths=0.4, cbar_kws={"label": "Doc count"},
    )
    axes[0].set_title("Docs per channel × topic  (count)", fontsize=12)
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=45, labelsize=8)
    axes[0].tick_params(axis="y", rotation=0,  labelsize=9)

    # Right: normalised %
    sns.heatmap(
        pivot_pct, ax=axes[1], cmap="Blues", annot=True, fmt=".0f",
        linewidths=0.4, cbar_kws={"label": "% of channel docs"},
    )
    axes[1].set_title("Topic distribution per channel  (%)", fontsize=12)
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=45, labelsize=8)
    axes[1].tick_params(axis="y", rotation=0,  labelsize=9)

    plt.suptitle("Channel × Topic distribution  (top-15 channels)", fontsize=14, y=1.01)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "channel_topic_heatmap.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


# ── 8. Temporal topic trends ───────────────────────────────────────────────────

def export_temporal_analysis(results: pd.DataFrame, model):
    print("\n── Temporal topic trends ──")
    if results is None:
        print("  Skipped — results parquet not loaded")
        return

    ts_col = next((c for c in ["dt_utc_first", "dt_utc", "date"] if c in results.columns), None)
    if ts_col is None:
        print(f"  Skipped — no timestamp column found (tried dt_utc_first, dt_utc, date)")
        return

    labels = _topic_labels(model, top_k=3)
    df = results[["dominant_topic", ts_col]].copy()
    df[ts_col] = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
    df = df.dropna(subset=[ts_col])
    df["month"] = df[ts_col].dt.to_period("M").dt.to_timestamp()

    monthly = (
        df.groupby(["month", "dominant_topic"])
          .size()
          .unstack(fill_value=0)
          .rename(columns=labels)
    )

    # Smooth with rolling 2-month window
    monthly_smooth = monthly.rolling(window=2, min_periods=1).mean()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    # Top: stacked area chart (absolute)
    monthly.plot.area(ax=ax1, colormap="tab10", alpha=0.75, linewidth=0)
    ax1.set_title("Topic volume over time  (monthly doc count)", fontsize=12)
    ax1.set_ylabel("Documents")
    ax1.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=7)
    ax1.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # Bottom: line chart (smoothed)
    monthly_smooth.plot(ax=ax2, colormap="tab10", linewidth=1.6, marker="o", markersize=3)
    ax2.set_title("Topic trend  (2-month rolling average)", fontsize=12)
    ax2.set_ylabel("Documents (smoothed)")
    ax2.set_xlabel("Month")
    ax2.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=7)
    ax2.tick_params(axis="x", rotation=30)

    plt.suptitle("Temporal evolution of topics", fontsize=14, y=1.01)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "temporal_trends.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


# ── 9. Score distributions ─────────────────────────────────────────────────────

def export_score_distributions(doc_topic: np.ndarray, model):
    """
    Two plots:
      a) Box plots of each topic's per-document score (all docs).
      b) Box plots of the *dominant-topic* score only (how confident are assignments).
    """
    print("\n── Score distributions ──")
    labels = _topic_labels(model, top_k=3)
    n = doc_topic.shape[1]
    label_list = [labels.get(i, f"T{i}") for i in range(n)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # a) All-doc scores per topic (how strongly each topic scores across the corpus)
    ax1.boxplot(
        [doc_topic[:, i] for i in range(n)],
        labels=label_list,
        vert=True,
        patch_artist=True,
        medianprops=dict(color="black", linewidth=1.5),
        flierprops=dict(marker=".", alpha=0.2, markersize=3),
    )
    ax1.set_title("Topic score distribution  (all docs)", fontsize=12)
    ax1.set_ylabel("Score")
    ax1.tick_params(axis="x", rotation=45, labelsize=8)

    # b) Dominant-topic score per topic (assignment confidence)
    dominant = doc_topic.argmax(axis=1)
    max_score = doc_topic.max(axis=1)
    groups = [max_score[dominant == i] for i in range(n)]
    group_labels = [f"{labels.get(i,'T'+str(i))}\n(n={len(g)})" for i, g in enumerate(groups)]
    ax2.boxplot(
        groups,
        labels=group_labels,
        vert=True,
        patch_artist=True,
        medianprops=dict(color="black", linewidth=1.5),
        flierprops=dict(marker=".", alpha=0.2, markersize=3),
    )
    ax2.set_title("Assignment confidence  (dominant-topic score only)", fontsize=12)
    ax2.set_ylabel("Score")
    ax2.tick_params(axis="x", rotation=45, labelsize=8)

    plt.suptitle("Topic score quality metrics", fontsize=14)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "score_distributions.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    model, corpus, emb, doc_topic, results = load_all()

    print("\nBuilding TopicData...")
    topic_data = model.prepare_topic_data(corpus, embeddings=emb)

    # ── Turftopic built-ins ─────────────────────────────────────────────────────
    export_topic_tables(model, topic_data)
    export_representative_docs(topic_data, top_k=10)
    export_plotly_figures(topic_data)

    # ── Extended static analysis ────────────────────────────────────────────────
    export_word_barcharts(model, top_k=15)
    export_channel_topic_heatmap(results, model)
    export_temporal_analysis(results, model)
    export_score_distributions(doc_topic, model)

    # ── Datamapplot (L2-normalised UMAP) ────────────────────────────────────────
    export_datamapplot(model, emb, doc_topic)

    print(f"\nStatic outputs in: {OUT_DIR}/")
    print("\nFiles produced:")
    for f in sorted(os.listdir(OUT_DIR)):
        size = os.path.getsize(os.path.join(OUT_DIR, f))
        print(f"  {f:<40} {size/1024:>8.1f} KB")

    print("\nTo explore interactively run:")
    print("  launch_topicwizard(topic_data)")
