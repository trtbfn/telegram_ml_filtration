import pandas as pd
import os

# Paths
DATA_FILE = 'labeled_posts_with_predictions.parquet'
CORRECTIONS_FILE = 'label_corrections (1).csv'
OUTPUT_FILE = 'labeled_posts_corrected.parquet'
OUTPUT_CSV = 'labeled_posts_corrected.csv'

print("="*80)
print("APPLYING LABEL CORRECTIONS")
print("="*80)

# Load data
print(f"\n[1/4] Loading data...")
df = pd.read_parquet(DATA_FILE)
print(f"Loaded {len(df)} posts")

# Load corrections
print(f"\n[2/4] Loading corrections from: {CORRECTIONS_FILE}")
corrections = pd.read_csv(CORRECTIONS_FILE)
print(f"Found {len(corrections)} corrections")

# Show summary
print("\nCorrections summary:")
if 'new_label' in corrections.columns:
    print(corrections['new_label'].value_counts())
    
    # Count changes
    if 'old_label' in corrections.columns:
        changed = corrections[corrections['old_label'] != corrections['new_label']]
        kept_same = corrections[corrections['old_label'] == corrections['new_label']]
        print(f"\nActual changes: {len(changed)}")
        print(f"Kept same: {len(kept_same)}")

# Apply corrections
print(f"\n[3/4] Applying corrections...")
applied_count = 0

if 'row_index' in corrections.columns:
    for _, corr in corrections.iterrows():
        row_idx = corr['row_index']
        new_label = corr['new_label']
        
        if pd.notna(row_idx) and pd.notna(new_label) and row_idx < len(df):
            df.loc[row_idx, 'label'] = new_label
            applied_count += 1

print(f"Applied {applied_count} corrections")

# Recalculate match column
if 'predicted_label' in df.columns:
    df['match'] = df['label'] == df['predicted_label']
    
    # Calculate new accuracy
    print("\n" + "="*80)
    print("NEW ACCURACY AFTER CORRECTIONS")
    print("="*80)
    
    overall_accuracy = (df['match'].sum() / len(df)) * 100
    print(f"\nOverall Accuracy: {df['match'].sum()}/{len(df)} ({overall_accuracy:.2f}%)")
    
    # Label distribution
    print("\nLabel Distribution:")
    print(df['label'].value_counts())
    
    # Per-class accuracy
    print("\nPer-Class Accuracy:")
    for label in df['label'].unique():
        if pd.notna(label):
            label_df = df[df['label'] == label]
            correct = (label_df['predicted_label'] == label).sum()
            total_label = len(label_df)
            class_accuracy = (correct / total_label) * 100 if total_label > 0 else 0
            print(f"  {label}: {correct}/{total_label} ({class_accuracy:.2f}%)")
    
    # Confusion matrix
    print("\nConfusion Matrix:")
    confusion = pd.crosstab(
        df['label'],
        df['predicted_label'],
        rownames=['Actual'],
        colnames=['Predicted'],
        margins=True
    )
    print(confusion)

# Save corrected dataset
print(f"\n[4/4] Saving corrected dataset...")
df.to_parquet(OUTPUT_FILE)
print(f"[OK] Saved Parquet: {OUTPUT_FILE}")

df.to_csv(OUTPUT_CSV, index=False)
print(f"[OK] Saved CSV: {OUTPUT_CSV}")

print("\n" + "="*80)
print("DONE!")
print("="*80)
print(f"\nCorrected dataset saved to:")
print(f"  - {OUTPUT_FILE}")
print(f"  - {OUTPUT_CSV}")
print(f"\nYou can now use this corrected dataset for training!")

