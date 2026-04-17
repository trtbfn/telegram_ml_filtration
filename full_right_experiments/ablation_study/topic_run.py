"""
Ablation study — topic modelling step.

For every model variant defined in config.MODELS:
  1. Load the SentenceTransformer encoder.
  2. Encode the corpus (cached per model key → results/topics/<key>/embeddings.npy).
  3. Fit SemanticSignalSeparation (S³) with the shared hyperparameters.
  4. Save all artefacts needed by evaluate.py.

Outputs per model key  (results/topics/<key>/):
  embeddings.npy          — (n_docs, emb_dim)
  doc_topic.npy           — (n_docs, N_COMPONENTS)
  topics_words.csv        — top-20 words per topic with importance scores
  results.parquet         — full df + dominant_topic + topic_scores + label
  s3_model.joblib         — fitted S³ model (encoder stripped to avoid pickle issues)

Run:
  python topic_run.py                    # all models
  python topic_run.py giga_base          # single model key
"""

import os
import sys
import joblib
import argparse

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from turftopic import SemanticSignalSeparation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    DATA_PATH, MODELS, TOPICS_DIR,
    N_COMPONENTS, MIN_TEXT_LEN, RANDOM_STATE,
)

ENCODE_BATCH = 32   # reduce to 16 for Giga on low VRAM


# ── Corpus ────────────────────────────────────────────────────────────────────

def load_corpus(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)

    if "text_clean" in df.columns:
        df["_text"] = df["text_clean"].fillna("")
    else:
        from html.parser import HTMLParser
        import re

        class _S(HTMLParser):
            def __init__(self): super().__init__(); self._p = []
            def handle_data(self, d): self._p.append(d)
            def get_data(self): return " ".join(self._p)

        def _strip(html):
            s = _S(); s.feed(str(html))
            t = s.get_data()
            t = re.sub(r"https?://\S+", "", t)
            return re.sub(r"\s+", " ", t).strip()

        df["_text"] = df["html_unwrapped"].apply(_strip)

    df = df[df["_text"].str.len() >= MIN_TEXT_LEN].reset_index(drop=True)
    return df


# ── Embeddings (cached) ────────────────────────────────────────────────────────

def get_embeddings(
    model_key: str,
    encoder: SentenceTransformer,
    texts: list[str],
    out_dir: str,
) -> np.ndarray:
    cache = os.path.join(out_dir, "embeddings.npy")

    if os.path.exists(cache):
        emb = np.load(cache)
        if emb.shape[0] == len(texts):
            print(f"  Embeddings loaded from cache  {emb.shape}")
            return emb
        print(f"  Cache shape mismatch ({emb.shape[0]} vs {len(texts)}) — recomputing")

    print(f"  Encoding {len(texts)} docs …")
    emb = encoder.encode(
        texts,
        batch_size=ENCODE_BATCH,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    np.save(cache, emb)
    print(f"  Saved embeddings  {emb.shape}  → {cache}")
    return emb


# ── S³ topic modelling ─────────────────────────────────────────────────────────

def run_s3(
    model_key: str,
    model_cfg: dict,
    df: pd.DataFrame,
) -> None:
    out_dir = os.path.join(TOPICS_DIR, model_key)

    # Skip if all artefacts already exist
    if all(
        os.path.exists(os.path.join(out_dir, f))
        for f in ("embeddings.npy", "doc_topic.npy", "results.parquet", "topics_words.csv")
    ):
        print(f"[skip] {model_key}  (all artefacts exist)")
        return

    os.makedirs(out_dir, exist_ok=True)
    texts = df["_text"].tolist()

    print(f"\n{'='*60}")
    print(f"Model: {model_key}")
    print(f"  path : {model_cfg['path']}")
    print(f"  docs : {len(texts)}")
    print(f"{'='*60}")

    # ── 1. Load encoder ───────────────────────────────────────────────────────
    print("  Loading encoder …")
    encoder = SentenceTransformer(
        model_cfg["path"],
        trust_remote_code=model_cfg["trust_remote_code"],
    )

    # ── 2. Embed corpus ───────────────────────────────────────────────────────
    emb = get_embeddings(model_key, encoder, texts, out_dir)

    # ── 3. Fit S³ ─────────────────────────────────────────────────────────────
    print(f"  Fitting S³  (n_components={N_COMPONENTS}) …")
    s3 = SemanticSignalSeparation(
        n_components=N_COMPONENTS,
        feature_importance="axial",
        encoder=encoder,
        random_state=RANDOM_STATE,
    )
    doc_topic = s3.fit_transform(texts, embeddings=emb)
    np.save(os.path.join(out_dir, "doc_topic.npy"), doc_topic)
    print(f"  doc_topic  {doc_topic.shape}")

    # ── 4. Save S³ model (encoder stripped to avoid trust_remote_code pickle) ─
    _enc = s3.encoder
    s3.encoder = None
    joblib.dump(s3, os.path.join(out_dir, "s3_model.joblib"))
    s3.encoder = _enc

    # ── 5. Topic words CSV ────────────────────────────────────────────────────
    rows = []
    for tid, word_list in s3.get_topics(top_k=20):
        for rank, (word, score) in enumerate(word_list):
            rows.append({"topic_id": tid, "rank": rank, "word": word, "score": score})
    tw_df = pd.DataFrame(rows)
    tw_df.to_csv(os.path.join(out_dir, "topics_words.csv"), index=False)

    # ── 6. Results parquet ────────────────────────────────────────────────────
    dominant = doc_topic.argmax(axis=1)
    score    = doc_topic.max(axis=1)

    result_df = df.drop(columns=["_text"]).copy()
    result_df["dominant_topic"] = dominant
    result_df["topic_score"]    = score
    for i in range(N_COMPONENTS):
        result_df[f"topic_{i}_score"] = doc_topic[:, i]
    result_df.to_parquet(os.path.join(out_dir, "results.parquet"), index=False)

    print(f"  Artefacts saved → {out_dir}/")


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "keys", nargs="*",
        help="Model keys to run (default: all). E.g.: giga_base giga_qlora",
    )
    args = parser.parse_args()

    keys_to_run = args.keys if args.keys else list(MODELS.keys())

    print(f"Loading corpus from {DATA_PATH} …")
    df = load_corpus(DATA_PATH)
    print(f"Corpus: {len(df)} documents\n")

    for key in keys_to_run:
        if key not in MODELS:
            print(f"[warn] Unknown model key '{key}' — skipping")
            continue
        try:
            run_s3(key, MODELS[key], df)
        except Exception as e:
            print(f"\nERROR during {key}: {e}")
            import traceback; traceback.print_exc()

    print("\n\nAll topic modelling done.")
    print("Next: python evaluate.py")
