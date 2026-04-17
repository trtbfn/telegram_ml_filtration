import streamlit as st
import pandas as pd

PARQUET_PATH = "13022026_data_extension/tldrs.parquet"
LABELS = ["article overview", "technical stuff", "other"]

st.set_page_config(page_title="TLDR Labeling", layout="wide")


def load_data():
    df = pd.read_parquet(PARQUET_PATH)
    if "tldr_labeling" not in df.columns:
        df["tldr_labeling"] = None
    if "tldr_labeling_confidence" not in df.columns:
        df["tldr_labeling_confidence"] = None
    return df


def save_data(df):
    df.to_parquet(PARQUET_PATH, index=False)


df = load_data()

# Sidebar filters
st.sidebar.header("Filter")
show = st.sidebar.radio("Show", ["Unlabeled only", "All", "Labeled only"])

if show == "Unlabeled only":
    filtered = df[df["tldr_labeling"].isna()].copy()
elif show == "Labeled only":
    filtered = df[df["tldr_labeling"].notna()].copy()
else:
    filtered = df.copy()

channels = ["All"] + sorted(filtered["channel"].dropna().unique().tolist())
ch = st.sidebar.selectbox("Channel", channels)
if ch != "All":
    filtered = filtered[filtered["channel"] == ch]

# Shuffle once per session
if "shuffle_seed" not in st.session_state:
    import random
    st.session_state.shuffle_seed = random.randint(0, 100_000)

if st.sidebar.button("Reshuffle"):
    import random
    st.session_state.shuffle_seed = random.randint(0, 100_000)
    st.session_state.idx = 0
    st.rerun()

filtered = filtered.sample(frac=1, random_state=st.session_state.shuffle_seed).reset_index(drop=False)

# Stats
total = len(df)
labeled_count = df["tldr_labeling"].notna().sum()
st.sidebar.markdown("---")
st.sidebar.metric("Labeled", f"{labeled_count}/{total}")
for lbl in LABELS:
    cnt = (df["tldr_labeling"] == lbl).sum()
    st.sidebar.write(f"- {lbl}: {cnt}")

# Main
st.title("TLDR Labeling")

if len(filtered) == 0:
    st.info("No posts matching current filter.")
    st.stop()

if "idx" not in st.session_state:
    st.session_state.idx = 0
if st.session_state.idx >= len(filtered):
    st.session_state.idx = 0

# Navigation
col1, col2, col3, col4 = st.columns([1, 1, 3, 1])
with col1:
    if st.button("Prev", use_container_width=True) and st.session_state.idx > 0:
        st.session_state.idx -= 1
        st.rerun()
with col2:
    if st.button("Next", use_container_width=True) and st.session_state.idx < len(filtered) - 1:
        st.session_state.idx += 1
        st.rerun()
with col3:
    jump = st.number_input(
        f"Post (1-{len(filtered)})", min_value=1, max_value=len(filtered),
        value=st.session_state.idx + 1, key="jump"
    )
    if jump - 1 != st.session_state.idx:
        st.session_state.idx = jump - 1
        st.rerun()
with col4:
    st.write(f"**{st.session_state.idx + 1} / {len(filtered)}**")

st.markdown("---")

row = filtered.iloc[st.session_state.idx]
orig_idx = row["index"]

# Metadata
mc1, mc2, mc3 = st.columns(3)
mc1.write(f"**Channel:** {row['channel']}")
mc2.write(f"**Post ID:** {int(row['post_id']) if pd.notna(row['post_id']) else 'N/A'}")
current_label = row["tldr_labeling"]
current_conf = row["tldr_labeling_confidence"]
mc3.write(f"**Current label:** {current_label if pd.notna(current_label) else '---'} ({current_conf if pd.notna(current_conf) else '---'})")

# Content
st.markdown("### Content")
html = row["content_html"] if pd.notna(row.get("content_html")) else ""
if html:
    st.markdown(html, unsafe_allow_html=True)
else:
    st.warning("No content_html available")
    plain = row["html_unwrapped"] if pd.notna(row.get("html_unwrapped")) else "[EMPTY]"
    st.text_area("", plain, height=200, label_visibility="collapsed")

# Label buttons
st.markdown("---")
not_sure = st.checkbox("not sure", value=False, key=f"unsure_{orig_idx}")

cols = st.columns(len(LABELS) + 1)
for i, lbl in enumerate(LABELS):
    with cols[i]:
        btn_type = "primary" if (pd.notna(current_label) and current_label == lbl) else "secondary"
        if st.button(lbl, use_container_width=True, type=btn_type):
            df.at[orig_idx, "tldr_labeling"] = lbl
            df.at[orig_idx, "tldr_labeling_confidence"] = "not sure" if not_sure else "sure"
            save_data(df)
            if st.session_state.idx < len(filtered) - 1:
                st.session_state.idx += 1
            st.rerun()

with cols[-1]:
    if st.button("Skip", use_container_width=True):
        if st.session_state.idx < len(filtered) - 1:
            st.session_state.idx += 1
            st.rerun()

# Progress
st.progress((st.session_state.idx + 1) / len(filtered))
