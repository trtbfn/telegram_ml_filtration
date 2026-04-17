import pandas as pd

df = pd.read_parquet(r'F:\repos\telegram_ml_tldr\02122025_esitmation\posts_not_labeled.parquet')
print('Shape:', df.shape)
print('Columns:', list(df.columns))
print('---')
print(df.head(2))














