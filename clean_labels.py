import pandas as pd
import sys
import io

# Fix Unicode encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Load data
df = pd.read_csv('labeled_posts.csv')
df['content_length'] = df['html_unwrapped'].fillna('').str.len()

print('='*80)
print('LABEL CLEANING ANALYSIS')
print('='*80)

# Original distribution
print('\nOriginal distribution:')
print(df['label'].value_counts())

# Identify likely mislabeled posts
# Rule: posts under 200 chars are very unlikely to be tldr
suspicious_tldr = df[(df['label'] == 'tldr') & (df['content_length'] < 200)]

print(f'\nSuspicious "tldr" labels (< 200 chars): {len(suspicious_tldr)} posts')
print(f'These are {len(suspicious_tldr)/len(df[df["label"] == "tldr"])*100:.1f}% of all tldr labels')

# Create a cleaned version
df_cleaned = df.copy()

# Auto-fix: Change very short "tldr" posts to "other"
df_cleaned.loc[(df_cleaned['label'] == 'tldr') & (df_cleaned['content_length'] < 200), 'label'] = 'other'

print('\n' + '='*80)
print('AFTER AUTO-CLEANING (< 200 chars → "other")')
print('='*80)
print('\nNew distribution:')
print(df_cleaned['label'].value_counts())

# Calculate impact
posts_changed = (df['label'] != df_cleaned['label']).sum()
print(f'\nPosts relabeled: {posts_changed}')

# Save cleaned version
output_file = 'labeled_posts_cleaned.csv'
df_cleaned.to_csv(output_file, index=False)
print(f'\nCleaned labels saved to: {output_file}')

# Show samples of what was changed
print('\n' + '='*80)
print('SAMPLE OF RELABELED POSTS (first 20):')
print('='*80)
changed = df[df['label'] != df_cleaned['label']]
for idx, row in changed.head(20).iterrows():
    content = row['html_unwrapped'] if pd.notna(row['html_unwrapped']) else '[EMPTY]'
    print(f'\n{row["channel"]}, Post {row["post_id"]} ({row["content_length"]} chars):')
    print(f'  "{content[:200]}"')
    print(f'  Changed: tldr → other')


