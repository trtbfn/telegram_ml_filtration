"""
S³ topic modeling — data generation.

Loads the full LAAJ-labeled dataset, encodes with Giga-Embeddings-instruct,
fits SemanticSignalSeparation, and writes all data artifacts.

Outputs
-------
embeddings_giga_full.npy        sentence embeddings (cached; re-used on reruns)
doc_topic_matrix.npy            (n_docs, n_topics) score matrix from S³
texts_clean.txt                 cleaned corpus, one doc per line (needed for model.refit / compass)
s3_model.joblib                 fitted SemanticSignalSeparation model (reload with joblib.load)
topic_modeling_results.parquet  full dataset + dominant_topic + per-topic scores
topics_words.csv                top-20 words per topic with importance scores
browsable_by_topic.csv          docs sorted by topic then score (open in Excel)

Run
---
    python topic_modeling_run.py
"""

import os

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from turftopic import SemanticSignalSeparation

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "refined_labels_data", "grouped_tldr.parquet")

MODEL_NAME   = os.path.join(BASE_DIR, "qlora_giga_merged")
MAX_SEQ_LEN  = 1024
N_COMPONENTS = 10
BATCH_SIZE   = 16
MIN_TEXT_LEN = 20

EMB_CACHE_PATH  = os.path.join(BASE_DIR, "embeddings_giga_full.npy")
DOC_TOPIC_PATH  = os.path.join(BASE_DIR, "doc_topic_matrix.npy")
TEXTS_PATH      = os.path.join(BASE_DIR, "texts_clean.txt")
S3_MODEL_PATH   = os.path.join(BASE_DIR, "s3_model.joblib")
RESULTS_PARQUET = os.path.join(BASE_DIR, "topic_modeling_results.parquet")
TOPICS_CSV      = os.path.join(BASE_DIR, "topics_words.csv")
BROWSE_CSV      = os.path.join(BASE_DIR, "browsable_by_topic.csv")


# ── Embedding ─────────────────────────────────────────────────────────────────

def get_embeddings(cache_path: str, encoder: SentenceTransformer, texts: list[str]) -> np.ndarray:
    if os.path.exists(cache_path):
        print(f"  Loading cached embeddings from {os.path.basename(cache_path)}")
        emb = np.load(cache_path)
        if emb.shape[0] == len(texts):
            return emb
        print(f"  Cache size mismatch ({emb.shape[0]} vs {len(texts)}), re-encoding...")

    print(f"  Encoding {len(texts)} texts...")
    emb = encoder.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    np.save(cache_path, emb)
    print(f"  Saved → {os.path.basename(cache_path)}")
    return emb


# ── S³ ────────────────────────────────────────────────────────────────────────

def run_s3(embeddings: np.ndarray, texts: list[str], encoder: SentenceTransformer) -> tuple[SemanticSignalSeparation, np.ndarray]:
    print(f"\n{'='*60}")
    print(f"S³ — docs={len(texts)}, emb_dim={embeddings.shape[1]}, n_components={N_COMPONENTS}")
    print(f"{'='*60}")

    model = SemanticSignalSeparation(
        n_components=N_COMPONENTS,
        feature_importance="axial",
        encoder=encoder,
        random_state=42,
    )
    doc_topic = model.fit_transform(texts, embeddings=embeddings)

    print("\nTopics (top-10 words):")
    for topic_id, word_list in model.get_topics(top_k=10):
        print(f"  [T{topic_id:2d}] {', '.join(w for w, _ in word_list)}")

    return model, doc_topic


# ── Save ──────────────────────────────────────────────────────────────────────

def save_topic_words(model: SemanticSignalSeparation, top_k: int = 20):
    rows = [
        {"topic_id": tid, "rank": rank, "word": word, "score": score}
        for tid, word_list in model.get_topics(top_k=top_k)
        for rank, (word, score) in enumerate(word_list)
    ]
    pd.DataFrame(rows).to_csv(TOPICS_CSV, index=False)
    print(f"  Saved → {os.path.basename(TOPICS_CSV)}")


def save_results_parquet(df_valid: pd.DataFrame, doc_topic: np.ndarray):
    result_df = df_valid.copy()
    result_df["dominant_topic"] = doc_topic.argmax(axis=1)
    result_df["topic_score"]    = doc_topic.max(axis=1)
    for i in range(N_COMPONENTS):
        result_df[f"topic_{i}_score"] = doc_topic[:, i]
    result_df.to_parquet(RESULTS_PARQUET, index=False)
    print(f"  Saved → {os.path.basename(RESULTS_PARQUET)}")


def save_browsable_csv(df_valid: pd.DataFrame, doc_topic: np.ndarray, model: SemanticSignalSeparation):
    dominant = doc_topic.argmax(axis=1)
    topic_labels = {
        tid: f"T{tid}: {', '.join(w for w, _ in wlist[:4])}"
        for tid, wlist in model.get_topics(top_k=4)
    }
    browse = pd.DataFrame({
        "dominant_topic": dominant,
        "topic_label":    [topic_labels[t] for t in dominant],
        "topic_score":    doc_topic.max(axis=1),
        "channel":        df_valid["channel"].values,
        "dt_utc_first":   df_valid["dt_utc_first"].values,
        "text_clean":     df_valid["text_clean"].values,
    })
    browse.sort_values(["dominant_topic", "topic_score"], ascending=[True, False]).to_csv(
        BROWSE_CSV, index=False, encoding="utf-8-sig"
    )
    print(f"  Saved → {os.path.basename(BROWSE_CSV)}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import torch

    print(f"Loading {INPUT_FILE}")
    df = pd.read_parquet(INPUT_FILE)
    print(f"  Total rows: {len(df)}")

    df_valid = df[df["text_clean"].str.len() >= MIN_TEXT_LEN].reset_index(drop=True)
    texts = df_valid["text_clean"].tolist()
    print(f"  After filtering: {len(texts)} docs — no truncation")

    print(f"\nLoading encoder: {MODEL_NAME}")
    encoder = SentenceTransformer(MODEL_NAME, trust_remote_code=True)
    encoder.max_seq_length = MAX_SEQ_LEN
    emb = get_embeddings(EMB_CACHE_PATH, encoder, texts)

    model, doc_topic = run_s3(emb, texts, encoder)
    del encoder
    torch.cuda.empty_cache()

    print("\nSaving data artifacts...")

    # embeddings (already cached above, confirm)
    np.save(EMB_CACHE_PATH, emb)
    print(f"  Saved → {os.path.basename(EMB_CACHE_PATH)}")

    # doc-topic score matrix
    np.save(DOC_TOPIC_PATH, doc_topic)
    print(f"  Saved → {os.path.basename(DOC_TOPIC_PATH)}")

    # cleaned corpus — one doc per line, needed for model.refit() / concept compass
    with open(TEXTS_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(texts))
    print(f"  Saved → {os.path.basename(TEXTS_PATH)}")

    # fitted S³ model — strip encoder before saving to avoid pickle issues
    # with trust_remote_code transformers_modules (re-attach encoder after if needed)
    import joblib
    _enc = model.encoder
    model.encoder = None
    joblib.dump(model, S3_MODEL_PATH)
    model.encoder = _enc
    print(f"  Saved → {os.path.basename(S3_MODEL_PATH)}")

    save_topic_words(model)
    save_results_parquet(df_valid, doc_topic)
    save_browsable_csv(df_valid, doc_topic, model)

    print(f"\nDone. Run topic_modeling_plots.py to generate graphics.")
