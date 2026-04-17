"""
Estimate approximate token counts for the full prompt (system + few-shots + post)
across all posts. Uses the same prompt-building logic as classify_posts_all.py.

Token approximation: len(text) / 4  (standard heuristic, ~4 chars/token for mixed
Russian/English/HTML content; actual count may differ by ±30% depending on tokenizer).
"""

import os
import glob
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(BASE_DIR)
PROMPTS_DIR = os.path.join(REPO_DIR, "13022026_data_extension")

SYSTEM_PROMPT_FILE = os.path.join(PROMPTS_DIR, "system_prompt.txt")
FEW_SHOTS_FILE = os.path.join(PROMPTS_DIR, "few_shots.txt")
CONTENT_COLUMN = "html_unwrapped"

# Parquet files to scan — add or remove paths as needed
DATA_SOURCES = [
    os.path.join(BASE_DIR, "posts_all.parquet"),
    os.path.join(PROMPTS_DIR, "enriched_data_without_fewshots.parquet"),
    os.path.join(REPO_DIR, "tme_parquet", "posts"),  # directory of individual files
]

CONTEXT_THRESHOLDS = [4096, 8192, 16384, 32768, 65536, 131072]


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def load_prompts():
    with open(SYSTEM_PROMPT_FILE, "r", encoding="utf-8") as f:
        system_prompt = f.read().strip()
    with open(FEW_SHOTS_FILE, "r", encoding="utf-8") as f:
        few_shots_raw = f.read().strip()
    return system_prompt, few_shots_raw


def parse_few_shots(few_shots_raw):
    blocks = few_shots_raw.split("Input:\n")
    pairs = []
    for block in blocks:
        block = block.strip()
        if not block or block == "{POST_CONTENT}\nOutput:":
            continue
        if "\nOutput:\n" in block:
            inp, out = block.split("\nOutput:\n", 1)
            out = out.strip()
            if out and inp.strip():
                pairs.append((inp.strip(), out.strip()))
    return pairs


def constant_token_count(system_prompt, few_shot_pairs):
    """Tokens that are the same for every post."""
    parts = [system_prompt]
    for inp, out in few_shot_pairs:
        parts.append(f"Input:\n{inp}\nOutput:")
        parts.append(out)
    # Final user message wrapper (without post content)
    parts.append("Input:\nOutput:")
    return sum(approx_tokens(p) for p in parts)


def collect_parquet_files(sources):
    files = []
    for src in sources:
        if os.path.isfile(src) and src.endswith(".parquet"):
            files.append(src)
        elif os.path.isdir(src):
            found = glob.glob(os.path.join(src, "*.parquet"))
            files.extend(sorted(found))
    return files


def load_posts(parquet_files):
    dfs = []
    for path in parquet_files:
        try:
            df = pd.read_parquet(path, columns=[CONTENT_COLUMN])
            df["_source"] = os.path.basename(path)
            dfs.append(df)
        except Exception as e:
            print(f"  [skip] {os.path.basename(path)}: {e}")
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)


def print_stats(label, values):
    values = np.array(values)
    percentiles = [50, 75, 90, 95, 99, 100]
    pct_values = np.percentile(values, percentiles)
    print(f"\n{'─'*50}")
    print(f"  {label}")
    print(f"{'─'*50}")
    print(f"  count : {len(values):,}")
    print(f"  mean  : {values.mean():,.0f}")
    print(f"  std   : {values.std():,.0f}")
    for p, v in zip(percentiles, pct_values):
        marker = " ← MAX" if p == 100 else ""
        print(f"  p{p:<3}  : {v:,.0f}{marker}")


def main():
    print("Loading prompts...")
    system_prompt, few_shots_raw = load_prompts()
    few_shot_pairs = parse_few_shots(few_shots_raw)

    constant_tokens = constant_token_count(system_prompt, few_shot_pairs)
    system_tokens = approx_tokens(system_prompt)
    fewshot_tokens = constant_tokens - approx_tokens("Input:\nOutput:") - system_tokens

    print(f"  System prompt  : ~{system_tokens:,} tokens  ({len(system_prompt):,} chars)")
    print(f"  Few-shot pairs : {len(few_shot_pairs)}  (~{fewshot_tokens:,} tokens)")
    print(f"  Constant total : ~{constant_tokens:,} tokens")

    parquet_files = collect_parquet_files(DATA_SOURCES)
    parquet_files = list(dict.fromkeys(parquet_files))  # deduplicate
    print(f"\nFound {len(parquet_files)} parquet file(s) to scan")

    df = load_posts(parquet_files)
    if df.empty:
        print("No posts found.")
        return

    print(f"Total posts loaded: {len(df):,}")

    # Compute per-post token counts
    contents = df[CONTENT_COLUMN].fillna("").astype(str)
    content_tokens = contents.apply(approx_tokens)
    total_tokens = content_tokens + constant_tokens
    char_lengths = contents.str.len()

    print_stats("Post content tokens (variable part)", content_tokens)
    print_stats("Full prompt tokens (constant + post)", total_tokens)
    print_stats("Post content chars", char_lengths)

    # Threshold analysis
    print(f"\n{'─'*50}")
    print("  Posts exceeding context window thresholds")
    print(f"{'─'*50}")
    for threshold in CONTEXT_THRESHOLDS:
        n = (total_tokens > threshold).sum()
        pct = 100 * n / len(total_tokens)
        print(f"  > {threshold:>7,} tokens : {n:>6,} posts  ({pct:.2f}%)")

    # Top 10 longest posts
    print(f"\n{'─'*50}")
    print("  Top 10 longest posts (full prompt tokens)")
    print(f"{'─'*50}")
    top10 = total_tokens.nlargest(10)
    for rank, (idx, tok) in enumerate(top10.items(), 1):
        src = df.loc[idx, "_source"] if "_source" in df.columns else "?"
        chars = char_lengths.loc[idx]
        print(f"  #{rank:2}  {tok:>7,} tokens  ({chars:>7,} chars)  [{src}]")


if __name__ == "__main__":
    main()
