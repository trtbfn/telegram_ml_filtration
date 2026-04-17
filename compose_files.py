import glob, pandas as pd

posts = pd.concat(
    [pd.read_parquet(p) for p in glob.glob("tme_parquet/posts/*.parquet")],
    ignore_index=True,
)
posts = posts.drop_duplicates(["channel", "post_id"], keep="last")

reactions = pd.concat(
    [pd.read_parquet(p) for p in glob.glob("tme_parquet/reactions/*.parquet")],
    ignore_index=True,
)
reactions = reactions.drop_duplicates(["channel", "post_id", "reaction"], keep="last")

long = reactions.merge(
    posts[["channel", "post_id", "post_url", "dt_utc", "views", "content_html"]],
    on=["channel", "post_id"],
    how="left",
).sort_values(["channel", "post_id", "reaction"])

long.to_parquet(
    "posts_with_reactions_long.parquet",
    index=False,
    engine="fastparquet",
    compression="zstd",
)
