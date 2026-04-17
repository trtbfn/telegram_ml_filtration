"""
Script to randomly sample posts by label class and create a balanced dataset.

Usage:
    python sample_dataset.py
    
    Or modify the parameters in the script:
    - INPUT_FILE: Path to input parquet file
    - OUTPUT_FILE: Path to output parquet file
    - TLDR_COUNT: Number of 'tldr' posts to sample
    - OTHER_COUNT: Number of 'other' posts to sample
    - SEED: Random seed for reproducibility
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Configuration
INPUT_FILE = r'F:\repos\telegram_ml_tldr\02122025_esitmation\posts_labeled.parquet'
OUTPUT_FILE = r'F:\repos\telegram_ml_tldr\02122025_esitmation\sampled_dataset.parquet'
TLDR_COUNT = 145
OTHER_COUNT = 355
SEED = 42  # For reproducibility
LABEL_COLUMN = 'predicted_label'  # Column name containing labels

def sample_dataset():
    """Sample posts by label class and create balanced dataset"""
    
    print("="*80)
    print("DATASET SAMPLING")
    print("="*80)
    print(f"Input file: {INPUT_FILE}")
    print(f"Output file: {OUTPUT_FILE}")
    print(f"Target samples: {TLDR_COUNT} 'tldr' + {OTHER_COUNT} 'other' = {TLDR_COUNT + OTHER_COUNT} total")
    print(f"Random seed: {SEED}")
    print("="*80)
    
    # Load data
    print("\n[1/4] Loading data...")
    if not Path(INPUT_FILE).exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")
    
    df = pd.read_parquet(INPUT_FILE)
    print(f"Loaded {len(df):,} posts")
    print(f"Columns: {df.columns.tolist()}")
    
    # Check if label column exists
    if LABEL_COLUMN not in df.columns:
        raise ValueError(f"Label column '{LABEL_COLUMN}' not found. Available columns: {df.columns.tolist()}")
    
    # Show distribution
    print("\n[2/4] Analyzing label distribution...")
    label_counts = df[LABEL_COLUMN].value_counts()
    print("\nLabel distribution in input file:")
    for label, count in label_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  {label}: {count:,} ({percentage:.2f}%)")
    
    # Filter for each class
    print("\n[3/4] Sampling posts...")
    
    # Get tldr posts
    tldr_posts = df[df[LABEL_COLUMN] == 'tldr'].copy()
    print(f"\nFound {len(tldr_posts):,} posts with label 'tldr'")
    
    if len(tldr_posts) < TLDR_COUNT:
        raise ValueError(
            f"Not enough 'tldr' posts! Requested {TLDR_COUNT}, but only {len(tldr_posts)} available."
        )
    
    # Get other posts
    other_posts = df[df[LABEL_COLUMN] == 'other'].copy()
    print(f"Found {len(other_posts):,} posts with label 'other'")
    
    if len(other_posts) < OTHER_COUNT:
        raise ValueError(
            f"Not enough 'other' posts! Requested {OTHER_COUNT}, but only {len(other_posts)} available."
        )
    
    # Sample randomly
    np.random.seed(SEED)
    
    sampled_tldr = tldr_posts.sample(n=TLDR_COUNT, random_state=SEED)
    print(f"✓ Sampled {len(sampled_tldr):,} 'tldr' posts")
    
    sampled_other = other_posts.sample(n=OTHER_COUNT, random_state=SEED)
    print(f"✓ Sampled {len(sampled_other):,} 'other' posts")
    
    # Combine samples
    sampled_df = pd.concat([sampled_tldr, sampled_other], ignore_index=True)
    
    # Shuffle the combined dataset
    sampled_df = sampled_df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    print(f"✓ Combined and shuffled: {len(sampled_df):,} total posts")
    
    # Verify final distribution
    print("\n[4/4] Verifying sampled dataset...")
    final_distribution = sampled_df[LABEL_COLUMN].value_counts()
    print("\nFinal label distribution:")
    for label, count in final_distribution.items():
        percentage = (count / len(sampled_df)) * 100
        print(f"  {label}: {count:,} ({percentage:.2f}%)")
    
    # Save to file
    print(f"\nSaving to: {OUTPUT_FILE}")
    sampled_df.to_parquet(OUTPUT_FILE, index=False)
    print("✅ Dataset saved successfully!")
    
    # Also save as CSV for easy inspection
    csv_output = OUTPUT_FILE.replace('.parquet', '.csv')
    sampled_df.to_csv(csv_output, index=False)
    print(f"✅ Also saved as CSV: {csv_output}")
    
    print("\n" + "="*80)
    print("SAMPLING COMPLETE")
    print("="*80)
    print(f"\nSummary:")
    print(f"  Input: {len(df):,} posts")
    print(f"  Output: {len(sampled_df):,} posts")
    print(f"    - 'tldr': {TLDR_COUNT}")
    print(f"    - 'other': {OTHER_COUNT}")
    print(f"\nFiles created:")
    print(f"  - {OUTPUT_FILE}")
    print(f"  - {csv_output}")
    print("="*80)
    
    return sampled_df


if __name__ == "__main__":
    try:
        sampled_df = sample_dataset()
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
