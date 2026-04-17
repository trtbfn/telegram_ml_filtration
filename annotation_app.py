import streamlit as st
import pandas as pd
import numpy as np
import os

# File paths
PARQUET_FILE = r"D:\projs\telegram_ml_tldr\posts_all.parquet"
ANNOTATIONS_FILE = "annotations.csv"
LABELED_POSTS_FILE = "labeled_posts.csv"

# Initialize session state
if "current_index" not in st.session_state:
    st.session_state.current_index = 0
if "annotations" not in st.session_state:
    # Load existing annotations if available
    if os.path.exists(ANNOTATIONS_FILE):
        st.session_state.annotations = (
            pd.read_csv(ANNOTATIONS_FILE).set_index("index")["label"].to_dict()
        )
    else:
        st.session_state.annotations = {}
if "random_order" not in st.session_state:
    # Generate random order once per session
    st.session_state.random_order = None


# Load data
@st.cache_data
def load_data():
    # Load main data
    data = pd.read_parquet(PARQUET_FILE)

    # Load previously labeled posts if available
    labeled_indices = set()
    if os.path.exists(LABELED_POSTS_FILE):
        prev_labeled_df = pd.read_csv(LABELED_POSTS_FILE)
        if (
            "post_id" in prev_labeled_df.columns
            and "channel" in prev_labeled_df.columns
        ):
            # Match by post_id and channel to get original indices
            for i, row in data.iterrows():
                if (
                    (prev_labeled_df["post_id"] == row["post_id"])
                    & (prev_labeled_df["channel"] == row["channel"])
                ).any():
                    labeled_indices.add(i)

    return data, labeled_indices


df, already_labeled = load_data()

# Create random order if not exists
if st.session_state.random_order is None:
    # Create shuffled indices
    indices = list(range(len(df)))
    np.random.shuffle(indices)
    st.session_state.random_order = indices


# Map current index to random order
def get_actual_index(display_index):
    return st.session_state.random_order[display_index]


def get_display_index(actual_index):
    return st.session_state.random_order.index(actual_index)


# App title
st.title("📝 Telegram Posts Annotation App")
st.markdown("---")

# Progress bar
total_rows = len(df)
annotated_count = len(st.session_state.annotations)
already_labeled_count = len(already_labeled)
progress = annotated_count / total_rows if total_rows > 0 else 0

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Posts", total_rows)
with col2:
    st.metric("Previously Labeled", already_labeled_count)
with col3:
    st.metric("Annotated Now", annotated_count)
with col4:
    st.metric("Progress", f"{progress*100:.1f}%")

st.progress(progress)
st.markdown("---")

# Navigation
col_nav1, col_nav2, col_nav3, col_nav4 = st.columns([1, 1, 2, 1])

with col_nav1:
    if st.button("⬅️ Previous", disabled=(st.session_state.current_index == 0)):
        st.session_state.current_index -= 1
        st.rerun()

with col_nav2:
    if st.button("Next ➡️", disabled=(st.session_state.current_index >= total_rows - 1)):
        st.session_state.current_index += 1
        st.rerun()

with col_nav3:
    # Jump to specific index
    jump_to = st.number_input(
        "Jump to index:",
        min_value=0,
        max_value=total_rows - 1,
        value=st.session_state.current_index,
        step=1,
    )
    if st.button("Go"):
        st.session_state.current_index = jump_to
        st.rerun()

with col_nav4:
    # Jump to next unannotated
    if st.button("Next Unannotated"):
        for i in range(st.session_state.current_index + 1, total_rows):
            actual_idx = get_actual_index(i)
            if (
                actual_idx not in st.session_state.annotations
                and actual_idx not in already_labeled
            ):
                st.session_state.current_index = i
                st.rerun()
                break

st.markdown("---")

# Current post info
current_display_idx = st.session_state.current_index
current_actual_idx = get_actual_index(current_display_idx)
current_row = df.iloc[current_actual_idx]

# Check if already labeled in previous session
is_previously_labeled = current_actual_idx in already_labeled

st.subheader(f"Post {current_display_idx + 1} of {total_rows}")
if is_previously_labeled:
    st.info("ℹ️ This post was labeled in a previous session")

# Display metadata
col_meta1, col_meta2, col_meta3 = st.columns(3)
with col_meta1:
    st.write(f"**Channel:** {current_row['channel']}")
with col_meta2:
    st.write(f"**Post ID:** {current_row['post_id']}")
with col_meta3:
    st.write(f"**Views:** {current_row['views']}")

if current_row["post_url"]:
    st.write(f"**URL:** {current_row['post_url']}")

# Display current label if exists
current_label = st.session_state.annotations.get(current_actual_idx, "Not labeled")
if current_label == "tldr":
    st.success(f"✅ Current label: **{current_label}**")
elif current_label == "other":
    st.info(f"ℹ️ Current label: **{current_label}**")
else:
    st.warning(f"⚠️ {current_label}")

st.markdown("---")

# Display content_html in a rendered box
st.subheader("Content:")
content_html = current_row["content_html"]

# Display the HTML content
st.markdown(
    f"""
    <style>
        .content-box {{ border: 2px solid #ddd; padding: 15px; border-radius: 5px; background-color: #f9f9f9; min-height: 100px; max-height: 500px; overflow-y: auto; }}
        .content-box, .content-box * {{ color: #1a1a1a !important; }}
        .content-box a {{ color: #0066cc !important; text-decoration: underline; }}
    </style>
    <div class="content-box">
        {content_html}
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("---")

# Labeling buttons
st.subheader("📌 Label this post:")

col_label1, col_label2, col_label3 = st.columns([1, 1, 2])

with col_label1:
    if st.button("🎯 TLDR", use_container_width=True, type="primary"):
        st.session_state.annotations[current_actual_idx] = "tldr"
        # Save to file
        annotations_df = pd.DataFrame(
            list(st.session_state.annotations.items()), columns=["index", "label"]
        )
        annotations_df.to_csv(ANNOTATIONS_FILE, index=False)
        # Auto-advance to next
        if st.session_state.current_index < total_rows - 1:
            st.session_state.current_index += 1
        st.rerun()

with col_label2:
    if st.button("❌ OTHER", use_container_width=True, type="secondary"):
        st.session_state.annotations[current_actual_idx] = "other"
        # Save to file
        annotations_df = pd.DataFrame(
            list(st.session_state.annotations.items()), columns=["index", "label"]
        )
        annotations_df.to_csv(ANNOTATIONS_FILE, index=False)
        # Auto-advance to next
        if st.session_state.current_index < total_rows - 1:
            st.session_state.current_index += 1
        st.rerun()

with col_label3:
    if st.button("🗑️ Clear Label", use_container_width=True):
        if current_actual_idx in st.session_state.annotations:
            del st.session_state.annotations[current_actual_idx]
            # Save to file
            annotations_df = pd.DataFrame(
                list(st.session_state.annotations.items()), columns=["index", "label"]
            )
            annotations_df.to_csv(ANNOTATIONS_FILE, index=False)
            st.rerun()

st.markdown("---")

# Export section
st.subheader("💾 Export & Settings")

col_export1, col_export2 = st.columns(2)

with col_export1:
    if st.button("📥 Export Labeled Data", use_container_width=True):
        if st.session_state.annotations:
            # Create a dataframe with annotations
            annotations_df = pd.DataFrame(
                list(st.session_state.annotations.items()), columns=["index", "label"]
            )
            annotations_df = annotations_df.sort_values("index")

            # Merge with original data
            labeled_df = df.copy()
            labeled_df["label"] = None
            for idx, label in st.session_state.annotations.items():
                labeled_df.loc[idx, "label"] = label

            # Export only labeled rows
            labeled_only = labeled_df[labeled_df["label"].notna()]
            export_file = "labeled_posts.csv"
            labeled_only.to_csv(export_file, index=False)

            st.success(
                f"✅ Exported {len(labeled_only)} labeled posts to {export_file}"
            )
        else:
            st.warning("No annotations to export yet!")

with col_export2:
    if st.button("🔀 Reshuffle Order", use_container_width=True):
        # Reshuffle the order
        indices = list(range(len(df)))
        np.random.shuffle(indices)
        st.session_state.random_order = indices
        st.session_state.current_index = 0
        st.success("✅ Order reshuffled! Starting from beginning.")
        st.rerun()

# Keyboard shortcuts info
with st.expander("⌨️ Tips"):
    st.markdown(
        f"""
    - Posts are shown in **random order** (shuffled at session start)
    - Previously labeled posts from `{LABELED_POSTS_FILE}` are loaded and tracked
    - Labels are automatically saved after each annotation to `{ANNOTATIONS_FILE}`
    - Use **Next Unannotated** to skip already labeled posts (both new and previous)
    - Use **Jump to index** to go to a specific post (index is in random order)
    - Export creates a CSV file with all labeled posts from this session
    - Your progress is automatically saved
    """
    )
