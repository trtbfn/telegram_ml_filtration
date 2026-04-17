"""
Group multi-part Telegram posts into single combined messages.

Loads refined_labels.parquet, re-applies the same 30-min time-window grouping,
then for each group sorts posts by dt_utc and concatenates html_unwrapped.

Output: one row per group (single posts become a group of size 1).

Output columns
--------------
channel         channel name
post_ids        list of post_ids in the group, sorted by dt_utc
n_posts         number of posts in the group
dt_utc_first    timestamp of earliest post in group
dt_utc_last     timestamp of latest post in group
html_unwrapped  concatenated html_unwrapped of all posts (sorted by dt_utc, joined with \\n\\n)
label           refined group label
priority_max    highest priority number present (1 = has manual label, 2 = auto only)

Run
---
    python group_messages.py
    (requires refined_labels.parquet — run refine_labels.py first)
"""

import os
import pandas as pd

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
INPUT_PATH  = os.path.join(BASE_DIR, "refined_labels.parquet")
OUTPUT_PATH = os.path.join(BASE_DIR, "grouped_messages.parquet")

TIME_WINDOW = pd.Timedelta(minutes=30)


# ── Time-based grouping (same logic as refine_labels.py) ─────────────────────

def assign_time_groups(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["dt_utc"] = pd.to_datetime(df["dt_utc"])
    df = df.sort_values(["channel", "dt_utc"]).reset_index(drop=True)
    df["time_group"] = (
        df.groupby("channel", group_keys=False)["dt_utc"]
          .transform(lambda s: s.diff().gt(TIME_WINDOW).cumsum())
    )
    df["_group_key"] = df["channel"].astype(str) + "__" + df["time_group"].astype(str)
    return df


# ── Aggregation ───────────────────────────────────────────────────────────────

def aggregate_group(group: pd.DataFrame) -> pd.Series:
    group = group.sort_values("dt_utc")
    return pd.Series({
        "channel":        group["channel"].iloc[0],
        "post_ids":       group["post_id"].tolist(),
        "n_posts":        len(group),
        "dt_utc_first":   group["dt_utc"].iloc[0],
        "dt_utc_last":    group["dt_utc"].iloc[-1],
        "html_unwrapped": "\n\n".join(group["html_unwrapped"].astype(str)),
        "label":          group["label"].iloc[0],   # all rows in group share same refined label
        "priority_max":   group["Priority"].max(),  # 1 = has manual, 2 = auto only
    })


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Loading {INPUT_PATH}")
    df = pd.read_parquet(INPUT_PATH)
    print(f"  Rows: {len(df)}")

    print("Assigning time groups...")
    df = assign_time_groups(df)

    print("Aggregating groups...")
    grouped = (
        df.groupby("_group_key", sort=False)
          .apply(aggregate_group, include_groups=False)
          .reset_index(drop=True)
    )

    # Stats
    print(f"\nResult:")
    print(f"  Total groups:        {len(grouped)}")
    print(f"  Single-post groups:  {(grouped['n_posts'] == 1).sum()}")
    print(f"  Multi-post groups:   {(grouped['n_posts'] > 1).sum()}")
    print(f"  Max posts in group:  {grouped['n_posts'].max()}")
    print(f"\n  Label distribution:")
    print(grouped["label"].value_counts().to_string(header=False))

    grouped.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nSaved → {OUTPUT_PATH}")
