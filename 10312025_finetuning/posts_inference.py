"""
Compute embeddings with your DoRA-finetuned encoder and add UMAP coords to posts_all.parquet.
- No visualization
- Writes columns: umap_x, umap_y
"""

import os
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
import umap.umap_ as umap
from tqdm import tqdm

# =================== PATHS ===================
ALL_POSTS_PATH = r"F:\repos\telegram_ml_tldr\10312025_finetuning\posts_all.parquet"

# Option 1: load the merged encoder-only checkpoint you saved earlier
ENCODER_DIR = r"F:\repos\telegram_ml_tldr\10312025_finetuning\dora_merged_encoder_only"

# Option 2 (alternative): load base + adapters (if you didn't merge)
# BASE_MODEL = "ai-forever/ru-en-RoSBERTa"
# ADAPTER_DIR = r"F:\repos\telegram_ml_tldr\10312025_finetuning\dora_cls_adapters_no_head"

# Output files
OUT_PARQUET = r"F:\repos\telegram_ml_tldr\10312025_finetuning\posts_all_with_umap.parquet"
# Optional CSV (comment if you don't want it)
OUT_CSV     = r"F:\repos\telegram_ml_tldr\10312025_finetuning\posts_all_with_umap.csv"

# =================== CONFIG ===================
TEXT_CANDIDATES = ['html_unwrapped', 'content_html', 'text', 'message', 'content', 'post', 'body']
MAX_LEN = 512
BATCH_SIZE = 128   # use 128 on GPU, 32–64 on CPU if OOM
SEED = 42

# UMAP params (tweak if desired)
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST    = 0.10
UMAP_METRIC      = "cosine"

# =================== SETUP ===================
torch.set_float32_matmul_precision("high")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device.upper()}")

# ---------- Load data ----------
print(f"Loading: {ALL_POSTS_PATH}")
df = pd.read_parquet(ALL_POSTS_PATH)
print(f"Total rows: {len(df):,}")

# Find a text column
text_col = None
for c in TEXT_CANDIDATES:
    if c in df.columns:
        text_col = c
        break
if text_col is None:
    # fallback: first object/string column
    for c in df.columns:
        if df[c].dtype == "object":
            text_col = c
            break
if text_col is None:
    raise ValueError("Could not find a text column. Set TEXT_CANDIDATES or specify manually.")

print(f"Using text column: {text_col}")

# Filter empty/null
df = df[df[text_col].notna()]
df[text_col] = df[text_col].astype(str)
df = df[df[text_col].str.strip() != ""].reset_index(drop=True)
print(f"After filtering empty texts: {len(df):,}")

# ---------- Load model ----------
# Option 1: merged encoder-only (RobertaModel)
print(f"Loading encoder from: {ENCODER_DIR}")
tokenizer = AutoTokenizer.from_pretrained(ENCODER_DIR, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
model = AutoModel.from_pretrained(ENCODER_DIR).to(device)
model.eval()

# # Option 2: base + adapters (UNCOMMENT if you didn't export merged encoder)
# from peft import PeftModel
# tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
# if tokenizer.pad_token is None:
#     tokenizer.pad_token = tokenizer.eos_token
# base_encoder = AutoModel.from_pretrained(BASE_MODEL).to(device)
# model = PeftModel.from_pretrained(base_encoder, ADAPTER_DIR).to(device)
# model.eval()

# ---------- Embedding function (mean pooling + L2 normalize) ----------
@torch.no_grad()
def encode_texts(texts, batch_size=BATCH_SIZE, max_len=MAX_LEN):
    embs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Encoding"):
        batch = texts[i:i+batch_size]
        # You can prefix if your training used a prefix; otherwise keep raw
        # batch = [f"search_document: {t[:500]}" for t in batch]   # enable if you trained with this prompt
        enc = tokenizer(
            batch, padding=True, truncation=True, max_length=max_len,
            return_tensors="pt"
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc)
        # Mean pooling with attention_mask
        mask = enc["attention_mask"].unsqueeze(-1)  # (B,T,1)
        summed = (out.last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        pooled = summed / counts
        # L2 normalize
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        embs.append(pooled.cpu())
    return torch.cat(embs, dim=0).numpy()

# ---------- Compute embeddings ----------
texts = df[text_col].tolist()
embeddings = encode_texts(texts)
print(f"Embeddings shape: {embeddings.shape}")  # (N, hidden_size)

# ---------- UMAP (2D) ----------
print("Running UMAP…")
umap_reducer = umap.UMAP(
    n_components=3,
    n_neighbors=UMAP_N_NEIGHBORS,
    min_dist=UMAP_MIN_DIST,
    metric=UMAP_METRIC,
    random_state=SEED,
    verbose=True
)
umap_3d = umap_reducer.fit_transform(embeddings)
print(f"UMAP shape: {umap_3d.shape}")

# ---------- Save with columns ----------
df["umap_x"] = umap_3d[:, 0]
df["umap_y"] = umap_3d[:, 1]
df["umap_z"] = umap_3d[:, 2]

# If you also want to keep embeddings, uncomment below (note: huge file):
# df["embedding"] = list(map(lambda v: np.asarray(v, dtype=np.float32), embeddings))

# Write Parquet (fast & compact)
os.makedirs(os.path.dirname(OUT_PARQUET), exist_ok=True)
df.to_parquet(OUT_PARQUET, index=False)
print(f"✓ Wrote: {OUT_PARQUET}")

# (Optional) Write CSV (bigger)
try:
    df.to_csv(OUT_CSV, index=False)
    print(f"✓ Wrote: {OUT_CSV}")
except Exception as e:
    print(f"(Skipping CSV) {e}")

print("Done.")
