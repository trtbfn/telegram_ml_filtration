import pandas as pd
import sys
import io

# Fix Unicode encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Load data
df_original = pd.read_csv('labeled_posts.csv')
df_original['content_length'] = df_original['html_unwrapped'].fillna('').str.len()

print('='*80)
print('EXTRACTING RELABELED POSTS')
print('='*80)

# Identify posts that were relabeled (< 200 chars and labeled as "tldr")
relabeled_posts = df_original[(df_original['label'] == 'tldr') & (df_original['content_length'] < 200)].copy()

print(f'\nFound {len(relabeled_posts)} posts that were relabeled from "tldr" to "other"')

# Add columns to show the change
relabeled_posts['original_label'] = 'tldr'
relabeled_posts['new_label'] = 'other'
relabeled_posts['reason'] = 'Too short (< 200 chars) for technical content'

# Sort by content length (shortest first) for easier review
relabeled_posts = relabeled_posts.sort_values('content_length')

# Save to CSV
output_file = 'relabeled_posts_177.csv'
relabeled_posts.to_csv(output_file, index=False)
print(f'Saved to: {output_file}')

# Show statistics
print('\n' + '='*80)
print('STATISTICS')
print('='*80)
print(f'\nContent length distribution:')
print(f'  Min: {relabeled_posts["content_length"].min()} chars')
print(f'  Max: {relabeled_posts["content_length"].max()} chars')
print(f'  Mean: {relabeled_posts["content_length"].mean():.1f} chars')
print(f'  Median: {relabeled_posts["content_length"].median():.1f} chars')

print(f'\nTop channels with relabeled posts:')
print(relabeled_posts['channel'].value_counts().head(10))

print('\n' + '='*80)
print('SAMPLE OF RELABELED POSTS (first 10):')
print('='*80)

for idx, row in relabeled_posts.head(10).iterrows():
    content = row['html_unwrapped'] if pd.notna(row['html_unwrapped']) else '[EMPTY]'
    print(f'\n{row["channel"]}, Post {row["post_id"]} ({row["content_length"]} chars):')
    print(f'  "{content}"')

print(f'\n\nAll {len(relabeled_posts)} relabeled posts saved to: {output_file}')


