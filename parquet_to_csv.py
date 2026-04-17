import pandas as pd

df = pd.read_parquet(r"D:\projs\telegram_ml_tldr\posts_all.parquet")  # local machine
df.to_csv(r"D:\projs\telegram_ml_tldr\posts_all.csv", index=False)
