"""
Label refinement for multi-part Telegram posts.

Builds all_df (Priority 1 = manual, Priority 2 = auto-labeled), groups posts
that belong to the same multi-message block (same channel, ≤30 min apart),
then resolves a single label for each group using the priority rules:

  1. If any Priority-1 row in the group has label "tldr"   → group = "tldr"
  2. Elif any Priority-1 row in the group has label "other" → group = "other"
  3. Elif any Priority-2 row in the group has label "other" → group = "other"
  4. Otherwise keep the original label (single-post group or all Priority-2 tldr)

Duplicate (channel, post_id) pairs that appear in both sources are resolved by
keeping the Priority-1 row (manual label takes precedence before grouping).

Output
------
refined_labels.parquet   one row per (channel, post_id), column `label` updated,
                         original label preserved in `label_original`

Run
---
    python refine_labels.py
"""

import os
import pandas as pd

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
MANUAL_PATH   = os.path.join(BASE_DIR, "labeled_test.parquet")
LAAJ_PATH     = os.path.join(BASE_DIR, "laaj_labeled", "all_laaj_labeled.parquet")
OUTPUT_PATH   = os.path.join(BASE_DIR, "refined_labels.parquet")

TIME_WINDOW = pd.Timedelta(minutes=30)


# ── Build all_df ──────────────────────────────────────────────────────────────

def build_all_df() -> pd.DataFrame:
    manual_df = pd.read_parquet(MANUAL_PATH)
    manual_df = manual_df.drop(
        columns=[c for c in ["Unnamed: 0", "predicted_label", "raw_response",
                              "classification_timestamp", "was_truncated", "match"]
                 if c in manual_df.columns]
    )
    manual_df = manual_df.rename(columns={"pred_glm-4.7-flash": "label"})
    manual_df["Priority"] = 1

    laaj_df = pd.read_parquet(LAAJ_PATH)
    laaj_df = laaj_df.drop(columns=[c for c in ["raw_response"] if c in laaj_df.columns])
    laaj_df = laaj_df.rename(columns={"pred_glm-4.7-flash": "label"})
    laaj_df["Priority"] = 2

    all_df = pd.concat([manual_df, laaj_df], ignore_index=True)
    print(f"  manual_df:  {len(manual_df):>6} rows  (Priority 1)")
    print(f"  laaj_df:    {len(laaj_df):>6} rows  (Priority 2)")
    print(f"  all_df:     {len(all_df):>6} rows  (before dedup)")
    return all_df


def deduplicate(all_df: pd.DataFrame) -> pd.DataFrame:
    """Keep Priority-1 row when (channel, post_id) exists in both sources."""
    all_df = all_df.sort_values("Priority")          # Priority 1 comes first
    deduped = all_df.drop_duplicates(subset=["channel", "post_id"], keep="first")
    deduped = deduped.reset_index(drop=True)
    print(f"  After dedup: {len(deduped):>6} rows  ({len(all_df)-len(deduped)} duplicates removed)")
    return deduped


# ── Time-based grouping ───────────────────────────────────────────────────────

def assign_time_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Add `time_group` column: integer ID unique within each channel."""
    df = df.copy()
    df["dt_utc"] = pd.to_datetime(df["dt_utc"])
    df = df.sort_values(["channel", "dt_utc"]).reset_index(drop=True)

    def _group_ids(channel_df: pd.DataFrame) -> pd.Series:
        gaps = channel_df["dt_utc"].diff().gt(TIME_WINDOW)
        return gaps.cumsum()

    df["time_group"] = (
        df.groupby("channel", group_keys=False)["dt_utc"]
          .transform(lambda s: s.diff().gt(TIME_WINDOW).cumsum())
    )
    # Make group ID globally unique: channel + time_group integer
    df["_group_key"] = df["channel"].astype(str) + "__" + df["time_group"].astype(str)
    return df


# ── Label resolution ──────────────────────────────────────────────────────────

def resolve_label(group: pd.DataFrame) -> str:
    """Apply priority rules to a group and return the resolved label."""
    p1 = group[group["Priority"] == 1]["label"]
    p2 = group[group["Priority"] == 2]["label"]

    # Rule 1 — Priority-1 "tldr" is the strongest signal
    if (p1 == "tldr").any():
        return "tldr"

    # Rule 2 — Priority-1 "other"
    if (p1 == "other").any():
        return "other"

    # Rule 3 — Priority-2 "other"
    if (p2 == "other").any():
        return "other"

    # Rule 4 — keep original (single post or all Priority-2 tldr)
    return group["label"].iloc[0]


def apply_refinement(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["label_original"] = df["label"]

    resolved = (
        df.groupby("_group_key", group_keys=False)
          .apply(lambda g: g.assign(label=resolve_label(g)), include_groups=True)
    )
    return resolved


# ── Stats ─────────────────────────────────────────────────────────────────────

def print_stats(df: pd.DataFrame):
    changed = df["label"] != df["label_original"]
    print(f"\nRefinement stats:")
    print(f"  Total rows:    {len(df)}")
    print(f"  Labels changed: {changed.sum()}")
    print(f"\n  Original distribution:")
    print(df["label_original"].value_counts().to_string(header=False))
    print(f"\n  Refined distribution:")
    print(df["label"].value_counts().to_string(header=False))

    # Breakdown of what changed
    changed_df = df[changed]
    if len(changed_df):
        print(f"\n  Change breakdown (original → refined):")
        print(
            changed_df.groupby(["label_original", "label"])
                      .size()
                      .rename("count")
                      .to_string()
        )


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Building all_df...")
    all_df = build_all_df()
    df     = deduplicate(all_df)

    print("\nAssigning time-based groups...")
    df = assign_time_groups(df)

    group_sizes = df.groupby("_group_key").size()
    multi = (group_sizes > 1).sum()
    print(f"  Total groups:        {len(group_sizes)}")
    print(f"  Multi-post groups:   {multi}")
    print(f"  Single-post groups:  {len(group_sizes) - multi}")

    print("\nApplying label refinement...")
    df = apply_refinement(df)

    print_stats(df)

    # Clean up helper columns before saving
    df = df.drop(columns=["time_group", "_group_key"])
    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nSaved → {OUTPUT_PATH}")
