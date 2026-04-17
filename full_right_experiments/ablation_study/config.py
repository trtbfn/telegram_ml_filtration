"""
Ablation study configuration.

Defines the model registry, training hyperparameters, and all output paths.
Run order:
  1. finetune.py    — fine-tune models that need it (TSDAE / SimCSE)
  2. topic_run.py   — embed corpus + fit S³ for every model variant
  3. evaluate.py    — compute metrics, produce article figures
"""

import os

# ── Directory layout ───────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))     # telegram_ml_tldr/

# Input data
DATA_PATH = os.path.join(
    ROOT_DIR, "full_right_experiments",
    "refined_labels_data", "grouped_tldr.parquet"
)

# Fine-tuned model weights produced by finetune.py
FT_DIR = os.path.join(BASE_DIR, "results", "finetuned")

# Cached embeddings + S³ outputs produced by topic_run.py
TOPICS_DIR = os.path.join(BASE_DIR, "results", "topics")

# Evaluation figures and tables produced by evaluate.py
FIGS_DIR = os.path.join(BASE_DIR, "results", "figures")

# Pre-existing QLoRA-merged Giga model
GIGA_MERGED = os.path.join(ROOT_DIR, "full_right_experiments", "qlora_giga_merged")


# ── S³ hyperparameters (same for all models — fair comparison) ─────────────────

N_COMPONENTS  = 10      # number of topics
MIN_TEXT_LEN  = 50      # minimum characters to include a document
RANDOM_STATE  = 42


# ── Fine-tuning hyperparameters ────────────────────────────────────────────────

TSDAE_CFG = dict(
    max_seq_len    = 1024,
    batch_size     = 8,     # reconstruction loss — quality not sensitive to batch size
    lr             = 3e-5,
    epochs         = 1,
    use_amp        = True,  # fp16 mixed precision — halves VRAM
)

SIMCSE_CFG = dict(
    max_seq_len       = 1024,
    batch_size        = 16,   # outer DataLoader batch — determines # negatives
    mini_batch_size   = 8,    # CachedMNRL inner mini-batch — THIS drives VRAM usage
    lr                = 2e-5,
    epochs            = 1,
    warmup_ratio      = 0.05,
    use_amp           = True,  # fp16 mixed precision
)


# ── Model registry ─────────────────────────────────────────────────────────────
#
# Each entry:
#   path             — HF model ID or local directory
#   trust_remote_code
#   finetune         — None | "tsdae" | "simcse"  (training method for the ft variant)
#   ft_base          — HF model ID to use as base for fine-tuning
#   label            — human-readable label for plots
#   family           — group for colour coding in figures

MODELS: dict[str, dict] = {

    # ── Tiny Russian BERT models → TSDAE domain adaptation ─────────────────────
    "sci-rus-tiny_base": dict(
        path              = "mlsa-iai-msu-lab/sci-rus-tiny",
        trust_remote_code = False,
        finetune          = None,
        ft_base           = None,
        label             = "sci-rus-tiny · base",
        family            = "BERT-tiny",
    ),
    "sci-rus-tiny_tsdae": dict(
        path              = os.path.join(FT_DIR, "sci-rus-tiny_tsdae"),
        trust_remote_code = False,
        finetune          = "tsdae",
        ft_base           = "mlsa-iai-msu-lab/sci-rus-tiny",
        label             = "sci-rus-tiny · TSDAE",
        family            = "BERT-tiny",
    ),

    "rubert-tiny2_base": dict(
        path              = "cointegrated/rubert-tiny2",
        trust_remote_code = False,
        finetune          = None,
        ft_base           = None,
        label             = "rubert-tiny2 · base",
        family            = "BERT-tiny",
    ),
    "rubert-tiny2_tsdae": dict(
        path              = os.path.join(FT_DIR, "rubert-tiny2_tsdae"),
        trust_remote_code = False,
        finetune          = "tsdae",
        ft_base           = "cointegrated/rubert-tiny2",
        label             = "rubert-tiny2 · TSDAE",
        family            = "BERT-tiny",
    ),

    # ── Medium encoder models → SimCSE domain adaptation ───────────────────────
    # (TSDAE incompatible: ModernBERT / BGE-M3 have no tied CausalLM decoder)
    "user2-base_base": dict(
        path              = "deepvk/USER2-base",
        trust_remote_code = False,
        finetune          = None,
        ft_base           = None,
        label             = "USER2-base · base",
        family            = "ModernBERT",
    ),
    "user2-base_simcse": dict(
        path              = os.path.join(FT_DIR, "user2-base_simcse"),
        trust_remote_code = False,
        finetune          = "simcse",
        ft_base           = "deepvk/USER2-base",
        label             = "USER2-base · SimCSE",
        family            = "ModernBERT",
    ),

    "user-bge-m3_base": dict(
        path              = "deepvk/USER-bge-m3",
        trust_remote_code = False,
        finetune          = None,
        ft_base           = None,
        label             = "USER-bge-m3 · base",
        family            = "BGE-M3",
    ),
    "user-bge-m3_simcse": dict(
        path              = os.path.join(FT_DIR, "user-bge-m3_simcse"),
        trust_remote_code = False,
        finetune          = "simcse",
        ft_base           = "deepvk/USER-bge-m3",
        label             = "USER-bge-m3 · SimCSE",
        family            = "BGE-M3",
    ),

    # ── Large decoder model → QLoRA SimCSE ─────────────────────────────────────
    "giga_base": dict(
        path              = "ai-sage/Giga-Embeddings-instruct",
        trust_remote_code = True,
        finetune          = None,
        ft_base           = None,
        label             = "Giga-Embed · base",
        family            = "Giga",
    ),
    "giga_qlora": dict(
        path              = GIGA_MERGED,      # pre-trained QLoRA SimCSE model
        trust_remote_code = True,
        finetune          = None,             # already fine-tuned — nothing to do
        ft_base           = None,
        label             = "Giga-Embed · QLoRA SimCSE",
        family            = "Giga",
    ),
}

# Ordered list for tables / plots (base always before ft within each family)
MODEL_ORDER = list(MODELS.keys())

# Families and their colours for figures
FAMILY_COLOURS = {
    "BERT-tiny":   "#4C72B0",
    "ModernBERT":  "#DD8452",
    "BGE-M3":      "#55A868",
    "Giga":        "#C44E52",
}
