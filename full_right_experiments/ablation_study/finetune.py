"""
Ablation study — fine-tuning step.

Trains two flavours of domain adaptation:
  TSDAE  → sci-rus-tiny, rubert-tiny2          (classic BERT, compatible)
  SimCSE → USER2-base, USER-bge-m3             (ModernBERT/BGE — no CausalLM decoder)

Giga-Embeddings (giga_qlora) is already fine-tuned via QLoRA — skipped here.
Models with finetune=None are base models — skipped here.

Run:
  python finetune.py
"""

import os
import sys

import pandas as pd
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, models
from sentence_transformers.datasets import DenoisingAutoEncoderDataset
from sentence_transformers.losses import (
    DenoisingAutoEncoderLoss,
    CachedMultipleNegativesRankingLoss,
)

# ── make config importable regardless of cwd ─────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    DATA_PATH, MODELS, FT_DIR,
    TSDAE_CFG, SIMCSE_CFG, MIN_TEXT_LEN,
)


# ── Text helpers ──────────────────────────────────────────────────────────────

def _get_texts(df: pd.DataFrame) -> list[str]:
    """Return clean texts from the dataframe."""
    if "text_clean" in df.columns:
        texts = df["text_clean"].fillna("").tolist()
    else:
        from html.parser import HTMLParser
        import re

        class _S(HTMLParser):
            def __init__(self):
                super().__init__(); self._p = []
            def handle_data(self, d): self._p.append(d)
            def get_data(self): return " ".join(self._p)

        def _strip(html):
            s = _S(); s.feed(str(html))
            t = s.get_data()
            t = re.sub(r"https?://\S+", "", t)
            return re.sub(r"\s+", " ", t).strip()

        texts = df["html_unwrapped"].apply(_strip).tolist()

    return [t for t in texts if len(t) >= MIN_TEXT_LEN]


# ── TSDAE ──────────────────────────────────────────────────────────────────────

def run_tsdae(model_name: str, texts: list[str], output_dir: str):
    cfg = TSDAE_CFG
    print(f"\n  method : TSDAE")
    print(f"  base   : {model_name}")
    print(f"  seq_len: {cfg['max_seq_len']}   batch: {cfg['batch_size']}   lr: {cfg['lr']}")
    print(f"  docs   : {len(texts)}")

    word_emb = models.Transformer(model_name, max_seq_length=cfg["max_seq_len"])
    pooling  = models.Pooling(word_emb.get_word_embedding_dimension(), pooling_mode="cls")
    model    = SentenceTransformer(modules=[word_emb, pooling])

    train_dataset   = DenoisingAutoEncoderDataset(texts)
    train_dataloader = DataLoader(train_dataset, batch_size=cfg["batch_size"], shuffle=True)

    loss = DenoisingAutoEncoderLoss(
        model,
        decoder_name_or_path=model_name,
        tie_encoder_decoder=True,
    )

    model.fit(
        train_objectives=[(train_dataloader, loss)],
        epochs=cfg["epochs"],
        weight_decay=0,
        scheduler="constantlr",
        optimizer_params={"lr": cfg["lr"]},
        use_amp=cfg.get("use_amp", False),
        show_progress_bar=True,
        output_path=output_dir,
    )
    print(f"  saved  → {output_dir}")


# ── SimCSE ─────────────────────────────────────────────────────────────────────

def run_simcse(model_name: str, texts: list[str], output_dir: str,
               trust_remote_code: bool = False):
    cfg = SIMCSE_CFG
    print(f"\n  method : SimCSE (CachedMNRL, anchor==positive)")
    print(f"  base   : {model_name}")
    print(f"  seq_len: {cfg['max_seq_len']}   batch: {cfg['batch_size']}   lr: {cfg['lr']}")
    print(f"  docs   : {len(texts)}")

    model = SentenceTransformer(model_name, trust_remote_code=trust_remote_code)
    model.max_seq_length = cfg["max_seq_len"]

    # SimCSE: anchor == positive (same text, two different dropout masks)
    examples = [InputExample(texts=[t, t]) for t in texts]
    loader   = DataLoader(examples, shuffle=True, batch_size=cfg["batch_size"])

    loss = CachedMultipleNegativesRankingLoss(
        model,
        mini_batch_size=cfg["mini_batch_size"],
    )

    warmup_steps = int(len(loader) * cfg["epochs"] * cfg["warmup_ratio"])
    model.fit(
        train_objectives=[(loader, loss)],
        epochs=cfg["epochs"],
        optimizer_params={"lr": cfg["lr"]},
        warmup_steps=warmup_steps,
        use_amp=cfg.get("use_amp", False),
        show_progress_bar=True,
        output_path=output_dir,
    )
    print(f"  saved  → {output_dir}")


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs(FT_DIR, exist_ok=True)

    print(f"Loading corpus from {DATA_PATH} …")
    df    = pd.read_parquet(DATA_PATH)
    texts = _get_texts(df)
    print(f"Corpus: {len(texts)} documents\n")

    for key, cfg in MODELS.items():
        method = cfg["finetune"]
        if method is None:
            print(f"[skip] {key}  (base model or already fine-tuned)")
            continue

        out_dir = cfg["path"]       # FT_DIR/... as set in config.py
        if os.path.isdir(out_dir):
            print(f"[skip] {key}  (already exists: {out_dir})")
            continue

        os.makedirs(out_dir, exist_ok=True)
        print(f"\n{'='*60}")
        print(f"Fine-tuning: {key}")
        print(f"{'='*60}")

        base = cfg["ft_base"]
        try:
            if method == "tsdae":
                run_tsdae(base, texts, out_dir)
            elif method == "simcse":
                run_simcse(base, texts, out_dir,
                           trust_remote_code=cfg["trust_remote_code"])
            else:
                print(f"  Unknown method '{method}' — skipping")
        except Exception as e:
            print(f"\nERROR during {key}: {e}")
            import traceback; traceback.print_exc()

    print("\n\nAll fine-tuning done.")
    print("Next: python topic_run.py")
