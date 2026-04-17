"""
Ablation study — evaluation and article figures.

Loads artefacts produced by topic_run.py and computes five metrics:

  TD   Topic Diversity          — % unique words in top-10 across all topics.
                                  Higher = topics cover more distinct vocabulary.
  AC   Assignment Confidence    — mean max(doc_topic, axis=1).
                                  Higher = model assigns documents decisively.
  ITS  Intra-topic Similarity   — mean cosine sim of docs within the same topic,
                                  macro-averaged. Higher = tighter clusters.
  SS   Silhouette Score         — sklearn silhouette on PCA-50 embeddings.
                                  Higher = better-separated clusters.
  LS   Label Separation         — 5-fold cross-val macro-F1 of a logistic
                                  regression on PCA-50 embeddings predicting
                                  the 'label' column (tldr vs other).
                                  Higher = embeddings encode the target signal.

Outputs  (results/figures/):
  ablation_metrics.csv          — full metric table (for the paper)
  ablation_metrics.tex          — LaTeX booktabs table
  bar_comparison.png            — grouped bar chart (all metrics × all models)
  label_separation.png          — focused bar chart for the LS metric
  umap_grid.png                 — 2×5 UMAP scatter grid (base vs fine-tuned)

Run:
  python evaluate.py
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import pairwise
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    MODELS, TOPICS_DIR, FIGS_DIR, MODEL_ORDER, FAMILY_COLOURS,
    N_COMPONENTS,
)


# ── Load artefacts ─────────────────────────────────────────────────────────────

def load_results(key: str) -> dict | None:
    d = os.path.join(TOPICS_DIR, key)
    needed = ("embeddings.npy", "doc_topic.npy", "results.parquet", "topics_words.csv")
    if not all(os.path.exists(os.path.join(d, f)) for f in needed):
        print(f"  [skip] {key} — artefacts missing")
        return None

    emb       = np.load(os.path.join(d, "embeddings.npy"))
    doc_topic = np.load(os.path.join(d, "doc_topic.npy"))
    results   = pd.read_parquet(os.path.join(d, "results.parquet"))
    tw        = pd.read_csv(os.path.join(d, "topics_words.csv"))
    return dict(emb=emb, doc_topic=doc_topic, results=results, tw=tw)


# ── Metrics ────────────────────────────────────────────────────────────────────

def metric_td(tw: pd.DataFrame, top_k: int = 10) -> float:
    """Topic Diversity: fraction of unique words in top-k across all topics."""
    top = tw[tw["rank"] < top_k]["word"].tolist()
    return len(set(top)) / len(top) if top else 0.0


def metric_ac(doc_topic: np.ndarray) -> float:
    """Assignment Confidence: mean max topic score per document."""
    return float(doc_topic.max(axis=1).mean())


def metric_its(emb: np.ndarray, doc_topic: np.ndarray) -> float:
    """Intra-topic Similarity: macro-avg mean cosine sim within each topic."""
    dominant = doc_topic.argmax(axis=1)
    sims = []
    for tid in range(doc_topic.shape[1]):
        idx = np.where(dominant == tid)[0]
        if len(idx) < 2:
            continue
        vecs = emb[idx]
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
        vecs_n = vecs / norms
        # mean upper-triangle cosine sim
        cos = vecs_n @ vecs_n.T
        n = len(idx)
        upper = cos[np.triu_indices(n, k=1)]
        sims.append(float(upper.mean()))
    return float(np.mean(sims)) if sims else 0.0


def metric_ss(emb: np.ndarray, doc_topic: np.ndarray, n_pca: int = 50) -> float:
    """Silhouette Score on PCA-reduced embeddings."""
    dominant = doc_topic.argmax(axis=1)
    n_pca = min(n_pca, emb.shape[1], emb.shape[0] - 1)
    reduced = PCA(n_components=n_pca, random_state=42).fit_transform(emb)
    try:
        return float(silhouette_score(reduced, dominant, sample_size=3000, random_state=42))
    except Exception:
        return float("nan")


def metric_ls(emb: np.ndarray, results: pd.DataFrame, n_pca: int = 50) -> float:
    """Label Separation: 5-fold CV macro-F1 (logistic regression, tldr vs other)."""
    if "label" not in results.columns:
        return float("nan")
    mask = results["label"].isin(["tldr", "other"])
    if mask.sum() < 50:
        return float("nan")
    y = LabelEncoder().fit_transform(results.loc[mask, "label"])
    X = emb[mask.values]
    n_pca = min(n_pca, X.shape[1], X.shape[0] - 1)
    X_r = PCA(n_components=n_pca, random_state=42).fit_transform(X)
    clf = LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)
    cv  = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X_r, y, cv=cv, scoring="f1_macro")
    return float(scores.mean())


def compute_all_metrics(key: str, data: dict) -> dict:
    return {
        "model_key": key,
        "label":     MODELS[key]["label"],
        "family":    MODELS[key]["family"],
        "finetune":  "base" if MODELS[key]["finetune"] is None else MODELS[key]["finetune"],
        "TD":  metric_td(data["tw"]),
        "AC":  metric_ac(data["doc_topic"]),
        "ITS": metric_its(data["emb"], data["doc_topic"]),
        "SS":  metric_ss(data["emb"], data["doc_topic"]),
        "LS":  metric_ls(data["emb"], data["results"]),
    }


# ── Tables ─────────────────────────────────────────────────────────────────────

_METRIC_NICE = {
    "TD":  "Topic Diversity ↑",
    "AC":  "Assignment Conf. ↑",
    "ITS": "Intra-topic Sim. ↑",
    "SS":  "Silhouette ↑",
    "LS":  "Label Sep. F1 ↑",
}
METRICS = list(_METRIC_NICE.keys())


def save_csv(df: pd.DataFrame, path: str):
    df.to_csv(path, index=False, float_format="%.4f")
    print(f"  Saved → {path}")


def save_latex(df: pd.DataFrame, path: str):
    cols = ["label"] + METRICS
    sub  = df[cols].copy()
    sub.columns = ["Model"] + list(_METRIC_NICE.values())

    # Bold the best value in each metric column
    def _bold(col):
        best = col.max()
        return col.apply(lambda v: f"\\textbf{{{v:.4f}}}" if v == best else f"{v:.4f}")

    for c in sub.columns[1:]:
        sub[c] = _bold(sub[c])

    latex = sub.to_latex(
        index=False, escape=False,
        column_format="l" + "r" * len(METRICS),
        caption="Ablation study — topic modelling quality metrics.",
        label="tab:ablation",
    )
    # Wrap with booktabs preamble hint
    latex = "% Requires \\usepackage{booktabs}\n" + latex
    with open(path, "w", encoding="utf-8") as f:
        f.write(latex)
    print(f"  Saved → {path}")


# ── Figures ────────────────────────────────────────────────────────────────────

def _family_colour(family: str) -> str:
    return FAMILY_COLOURS.get(family, "#888888")


def fig_bar_comparison(df: pd.DataFrame, out: str):
    """Grouped bar chart: all 5 metrics × all models."""
    n_models  = len(df)
    n_metrics = len(METRICS)
    width     = 0.8 / n_models

    fig, axes = plt.subplots(1, n_metrics, figsize=(4 * n_metrics, 6), sharey=False)

    colours = [_family_colour(f) for f in df["family"]]
    alphas  = [0.55 if ft == "base" else 1.0 for ft in df["finetune"]]

    for ax, metric in zip(axes, METRICS):
        vals = df[metric].tolist()
        xs   = np.arange(len(vals))
        for i, (v, c, a) in enumerate(zip(vals, colours, alphas)):
            ax.bar(i, v, color=c, alpha=a, width=0.75, edgecolor="white", linewidth=0.5)
        ax.set_title(_METRIC_NICE[metric], fontsize=9, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels(df["label"], rotation=45, ha="right", fontsize=7)
        ax.set_ylim(0, max(vals) * 1.15 if max(vals) > 0 else 1)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}"))

    # Legend: family colours + base/ft alpha
    legend_patches = [
        mpatches.Patch(color=c, label=f) for f, c in FAMILY_COLOURS.items()
    ]
    legend_patches += [
        mpatches.Patch(color="grey", alpha=0.55, label="base"),
        mpatches.Patch(color="grey", alpha=1.0,  label="fine-tuned"),
    ]
    fig.legend(handles=legend_patches, loc="upper center",
               ncol=len(legend_patches), fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    plt.suptitle("Ablation study — topic modelling quality", fontsize=13, y=1.06)
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


def fig_label_separation(df: pd.DataFrame, out: str):
    """Focused bar chart: Label Separation F1 with delta annotations."""
    fig, ax = plt.subplots(figsize=(10, 5))
    colours = [_family_colour(f) for f in df["family"]]
    alphas  = [0.55 if ft == "base" else 1.0 for ft in df["finetune"]]
    xs      = np.arange(len(df))
    vals    = df["LS"].tolist()

    bars = ax.bar(xs, vals, color=colours, alpha=1.0, width=0.6,
                  edgecolor="white", linewidth=0.5)
    for bar, a in zip(bars, alphas):
        bar.set_alpha(a)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    # Annotate gain: fine-tuned vs its base sibling
    base_pairs = {
        "sci-rus-tiny_tsdae":   "sci-rus-tiny_base",
        "rubert-tiny2_tsdae":   "rubert-tiny2_base",
        "user2-base_simcse":    "user2-base_base",
        "user-bge-m3_simcse":   "user-bge-m3_base",
        "giga_qlora":           "giga_base",
    }
    key_to_idx = {k: i for i, k in enumerate(df["model_key"])}
    for ft_key, base_key in base_pairs.items():
        if ft_key not in key_to_idx or base_key not in key_to_idx:
            continue
        fi = key_to_idx[ft_key]
        bi = key_to_idx[base_key]
        delta = vals[fi] - vals[bi]
        sign  = "+" if delta >= 0 else ""
        ax.annotate(
            f"{sign}{delta:.3f}",
            xy=(fi, vals[fi] + 0.02),
            fontsize=7, ha="center", color="green" if delta >= 0 else "red",
            fontweight="bold",
        )

    ax.set_xticks(xs)
    ax.set_xticklabels(df["label"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Macro-F1 (5-fold CV)", fontsize=10)
    ax.set_title("Label Separation (tldr vs other) — key metric for article", fontsize=12)
    ax.set_ylim(0, max(vals) * 1.25)
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8, label="random baseline")
    ax.legend(fontsize=8)

    legend_patches = [
        mpatches.Patch(color=c, label=f) for f, c in FAMILY_COLOURS.items()
    ] + [
        mpatches.Patch(color="grey", alpha=0.55, label="base"),
        mpatches.Patch(color="grey", alpha=1.0,  label="fine-tuned"),
    ]
    fig.legend(handles=legend_patches, loc="upper right", fontsize=7, frameon=True)
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


def fig_umap_grid(all_data: dict[str, dict], df: pd.DataFrame, out: str):
    """2×5 UMAP grid: base (top row) vs fine-tuned (bottom row)."""
    try:
        import umap as umap_lib
    except ImportError:
        print("  umap-learn not installed — skipping UMAP grid")
        return

    # Pair up base / fine-tuned
    pairs = [
        ("sci-rus-tiny_base",  "sci-rus-tiny_tsdae"),
        ("rubert-tiny2_base",  "rubert-tiny2_tsdae"),
        ("user2-base_base",    "user2-base_simcse"),
        ("user-bge-m3_base",   "user-bge-m3_simcse"),
        ("giga_base",          "giga_qlora"),
    ]
    pairs = [(b, f) for b, f in pairs if b in all_data and f in all_data]
    if not pairs:
        print("  No paired models available — skipping UMAP grid")
        return

    n_cols = len(pairs)
    fig, axes = plt.subplots(2, n_cols, figsize=(4 * n_cols, 8))

    cmap = plt.cm.get_cmap("tab10", N_COMPONENTS)

    for col, (base_key, ft_key) in enumerate(pairs):
        for row, key in enumerate([base_key, ft_key]):
            ax   = axes[row, col]
            data = all_data[key]
            emb  = data["emb"]
            dom  = data["doc_topic"].argmax(axis=1)

            # Use a sample for speed
            idx = np.random.default_rng(42).choice(len(emb), size=min(2000, len(emb)), replace=False)
            from sklearn.preprocessing import normalize
            emb_n = normalize(emb[idx])
            dom_s = dom[idx]

            coords = umap_lib.UMAP(
                n_components=2, random_state=42,
                n_neighbors=15, min_dist=0.1,
                metric="cosine", init="random",
            ).fit_transform(emb_n)

            for tid in range(N_COMPONENTS):
                mask = dom_s == tid
                ax.scatter(
                    coords[mask, 0], coords[mask, 1],
                    s=4, alpha=0.5, color=cmap(tid),
                    rasterized=True,
                )

            label = MODELS[key]["label"]
            ax.set_title(label, fontsize=8, fontweight="bold" if row == 1 else "normal")
            ax.set_xticks([]); ax.set_yticks([])
            if col == 0:
                ax.set_ylabel("Base" if row == 0 else "Fine-tuned", fontsize=9)

    plt.suptitle("UMAP projections — base vs fine-tuned (coloured by dominant topic)",
                 fontsize=12, y=1.01)
    plt.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs(FIGS_DIR, exist_ok=True)

    print("Loading artefacts …")
    all_data = {}
    for key in MODEL_ORDER:
        d = load_results(key)
        if d is not None:
            all_data[key] = d

    if not all_data:
        print("No results found. Run topic_run.py first.")
        sys.exit(1)

    print(f"\nComputing metrics for {len(all_data)} model variants …")
    rows = []
    for key in MODEL_ORDER:
        if key not in all_data:
            continue
        print(f"  {key} …", end=" ", flush=True)
        row = compute_all_metrics(key, all_data[key])
        rows.append(row)
        print(f"TD={row['TD']:.3f}  AC={row['AC']:.3f}  "
              f"ITS={row['ITS']:.3f}  SS={row['SS']:.3f}  LS={row['LS']:.3f}")

    metrics_df = pd.DataFrame(rows)

    # ── Save tables ──────────────────────────────────────────────────────────
    print("\nSaving tables …")
    save_csv(metrics_df, os.path.join(FIGS_DIR, "ablation_metrics.csv"))
    save_latex(metrics_df, os.path.join(FIGS_DIR, "ablation_metrics.tex"))

    # ── Save figures ─────────────────────────────────────────────────────────
    print("\nGenerating figures …")
    fig_bar_comparison(metrics_df, os.path.join(FIGS_DIR, "bar_comparison.png"))
    fig_label_separation(metrics_df, os.path.join(FIGS_DIR, "label_separation.png"))
    fig_umap_grid(all_data, metrics_df, os.path.join(FIGS_DIR, "umap_grid.png"))

    print(f"\nDone. All outputs in: {FIGS_DIR}/")
