import streamlit as st
import pandas as pd
import os

# Page config
st.set_page_config(
    page_title="Fix Mismatched Labels",
    page_icon="✏️",
    layout="wide"
)

# Paths
DATA_FILE = 'labeled_posts_with_predictions.parquet'
CORRECTIONS_FILE = 'label_corrections.csv'
CORRECTED_DATA_FILE = 'labeled_posts_corrected.parquet'

# Load data
@st.cache_data
def load_data():
    df = pd.read_parquet(DATA_FILE)
    # Add match column if not exists
    if 'match' not in df.columns:
        df['match'] = df['label'] == df['predicted_label']
    return df

# Load or create corrections (no caching - always fresh)
def load_corrections():
    if os.path.exists(CORRECTIONS_FILE):
        df = pd.read_csv(CORRECTIONS_FILE)
        # Ensure it has the right columns
        required_cols = ['row_index', 'channel', 'post_id', 'old_label', 'new_label', 'timestamp']
        for col in required_cols:
            if col not in df.columns:
                df[col] = None
        return df
    else:
        return pd.DataFrame(columns=['row_index', 'channel', 'post_id', 'old_label', 'new_label', 'timestamp'])

def save_correction(row_index, channel, post_id, old_label, new_label):
    corrections = load_corrections()
    
    # Remove existing correction for this row (if any exist)
    if len(corrections) > 0 and 'row_index' in corrections.columns:
        corrections = corrections[corrections['row_index'] != row_index]
    
    # Add new correction
    new_row = pd.DataFrame([{
        'row_index': row_index,
        'channel': channel,
        'post_id': post_id,
        'old_label': old_label,
        'new_label': new_label,
        'timestamp': pd.Timestamp.now()
    }])
    
    corrections = pd.concat([corrections, new_row], ignore_index=True)
    corrections.to_csv(CORRECTIONS_FILE, index=False)
    
    return corrections

# Title
st.title("✏️ Fix Mismatched Labels")
st.markdown("**Review posts where manual label ≠ model prediction**")

# Load data
df = load_data()
corrections = load_corrections()

# Get only mismatched posts
mismatches = df[df['match'] == False].copy()

# Add content length if not exists
if 'content_length' not in mismatches.columns:
    mismatches['content_length'] = mismatches['html_unwrapped'].fillna('').str.len()

# Apply existing corrections to exclude from mismatches
if len(corrections) > 0 and 'row_index' in corrections.columns:
    corrected_indices = corrections['row_index'].tolist()
    mismatches = mismatches[~mismatches.index.isin(corrected_indices)]

mismatches = mismatches.reset_index(drop=False)
mismatches = mismatches.rename(columns={'index': 'row_index'})

# Sidebar filters
st.sidebar.header("Filters")

# Mismatch type filter
mismatch_types = st.sidebar.radio(
    "Mismatch Type:",
    ["All Mismatches", "Manual: tldr → Model: other", "Manual: other → Model: tldr"]
)

if mismatch_types == "Manual: tldr → Model: other":
    mismatches = mismatches[(mismatches['label'] == 'tldr') & (mismatches['predicted_label'] == 'other')]
elif mismatch_types == "Manual: other → Model: tldr":
    mismatches = mismatches[(mismatches['label'] == 'other') & (mismatches['predicted_label'] == 'tldr')]

# Channel filter
if len(mismatches) > 0:
    channels = ['All'] + sorted(mismatches['channel'].dropna().unique().tolist())
    selected_channel = st.sidebar.selectbox("Channel", channels)
    if selected_channel != 'All':
        mismatches = mismatches[mismatches['channel'] == selected_channel]
else:
    st.sidebar.info("No mismatches to filter")

# Length filter
if len(mismatches) > 0:
    min_len = int(mismatches['content_length'].min())
    max_len = int(mismatches['content_length'].max())
    length_range = st.sidebar.slider("Content Length", min_len, max_len, (min_len, max_len))
    mismatches = mismatches[(mismatches['content_length'] >= length_range[0]) & (mismatches['content_length'] <= length_range[1])]

# Sort
if len(mismatches) > 0:
    sort_by = st.sidebar.selectbox(
        "Sort by",
        ["Content Length (Shortest)", "Content Length (Longest)", "Channel Name"]
    )

    if sort_by == "Content Length (Shortest)":
        mismatches = mismatches.sort_values('content_length', ascending=True)
    elif sort_by == "Content Length (Longest)":
        mismatches = mismatches.sort_values('content_length', ascending=False)
    else:
        mismatches = mismatches.sort_values('channel', ascending=True)

    mismatches = mismatches.reset_index(drop=True)

# Stats
st.markdown("---")
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Mismatches Left", len(mismatches))
with col2:
    st.metric("Corrections Made", len(corrections))
with col3:
    total_mismatches = len(df[df['match'] == False])
    st.metric("Total Mismatches", total_mismatches)
with col4:
    if total_mismatches > 0:
        progress_pct = (len(corrections) / total_mismatches) * 100
        st.metric("Progress", f"{progress_pct:.1f}%")

st.markdown("---")

# Main content
if len(mismatches) > 0:
    # Initialize session state
    if 'current_idx' not in st.session_state:
        st.session_state.current_idx = 0
    
    # Ensure valid index
    if st.session_state.current_idx >= len(mismatches):
        st.session_state.current_idx = 0
    
    # Navigation
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col1:
        if st.button("◀️ Previous", use_container_width=True, disabled=(st.session_state.current_idx == 0)):
            st.session_state.current_idx -= 1
            st.rerun()
    
    with col2:
        st.write(f"**Post {st.session_state.current_idx + 1} of {len(mismatches)}**")
        progress = (st.session_state.current_idx + 1) / len(mismatches)
        st.progress(progress)
    
    with col3:
        if st.button("Next ▶️", use_container_width=True, disabled=(st.session_state.current_idx >= len(mismatches) - 1)):
            st.session_state.current_idx += 1
            st.rerun()
    
    st.markdown("---")
    
    # Get current post
    current_post = mismatches.iloc[st.session_state.current_idx]
    row_idx = current_post['row_index']
    
    # Metadata
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.write(f"**Channel:** {current_post['channel']}")
    with col2:
        st.write(f"**Post ID:** {int(current_post['post_id']) if pd.notna(current_post['post_id']) else 'N/A'}")
    with col3:
        st.write(f"**Length:** {int(current_post['content_length'])} chars")
    with col4:
        if pd.notna(current_post.get('post_url')):
            st.markdown(f"[🔗 View Original]({current_post['post_url']})")
    
    # Labels - side by side comparison
    st.markdown("### 🏷️ Which label is correct?")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Your Manual Label")
        if current_post['label'] == 'tldr':
            st.info("# 📘 tldr", icon="📘")
        else:
            st.warning("# 📄 other", icon="📄")
        
        # Button to accept manual label
        if st.button(
            f"✅ Keep as '{current_post['label']}'",
            use_container_width=True,
            type="primary",
            key="keep_manual"
        ):
            save_correction(row_idx, current_post['channel'], current_post['post_id'], 
                          current_post['label'], current_post['label'])
            st.success(f"Kept as '{current_post['label']}'")
            # Don't increment - filtering will show next post automatically
            st.rerun()
    
    with col2:
        st.markdown("#### Model Prediction")
        if current_post['predicted_label'] == 'tldr':
            st.success("# 📗 tldr", icon="📗")
        else:
            st.error("# 📕 other", icon="📕")
        
        # Button to accept model prediction
        if st.button(
            f"✅ Change to '{current_post['predicted_label']}'",
            use_container_width=True,
            type="secondary",
            key="accept_model"
        ):
            save_correction(row_idx, current_post['channel'], current_post['post_id'], 
                          current_post['label'], current_post['predicted_label'])
            st.success(f"Changed to '{current_post['predicted_label']}'")
            # Don't increment - filtering will show next post automatically
            st.rerun()
    
    # Content display
    st.markdown("---")
    st.markdown("### 📄 Post Content")
    
    content = current_post['html_unwrapped'] if pd.notna(current_post['html_unwrapped']) else '[EMPTY]'
    
    # Content in expandable box
    with st.container():
        st.markdown("**Plain Text:**")
        st.text_area("Content", content, height=250, key=f"content_display_{row_idx}", label_visibility="collapsed")
    
    # Additional info in expanders
    col1, col2 = st.columns(2)
    
    with col1:
        with st.expander("🔖 HTML Content"):
            if pd.notna(current_post.get('content_html')):
                st.code(current_post['content_html'], language='html')
    
    with col2:
        with st.expander("ℹ️ Metadata"):
            st.write(f"**Date:** {current_post.get('dt_utc', 'N/A')}")
            st.write(f"**Views:** {current_post.get('views', 'N/A')}")
            if pd.notna(current_post.get('reactions_json')):
                st.write(f"**Reactions:** {current_post['reactions_json']}")
    
    # Skip button at bottom
    st.markdown("---")
    if st.button("⏭️ Skip (don't change)", use_container_width=True):
        if st.session_state.current_idx < len(mismatches) - 1:
            st.session_state.current_idx += 1
            st.rerun()
        else:
            st.info("This is the last post!")

else:
    st.success("🎉 All mismatches reviewed!")
    st.balloons()
    
    if len(corrections) > 0:
        st.info(f"You made {len(corrections)} corrections. Click 'Apply Corrections' in the sidebar to save the updated dataset.")

# Sidebar - Corrections summary and export
st.sidebar.markdown("---")
st.sidebar.subheader("📊 Corrections Summary")

if len(corrections) > 0 and 'new_label' in corrections.columns:
    st.sidebar.metric("Total Corrections", len(corrections))
    
    # Count changes
    changed_to_tldr = len(corrections[corrections['new_label'] == 'tldr'])
    changed_to_other = len(corrections[corrections['new_label'] == 'other'])
    if 'old_label' in corrections.columns:
        kept_same = len(corrections[corrections['old_label'] == corrections['new_label']])
    else:
        kept_same = 0
    
    st.sidebar.write(f"**Changed to 'tldr':** {changed_to_tldr}")
    st.sidebar.write(f"**Changed to 'other':** {changed_to_other}")
    st.sidebar.write(f"**Kept same:** {kept_same}")
    
    # Download corrections
    csv = corrections.to_csv(index=False)
    st.sidebar.download_button(
        "📥 Download Corrections",
        csv,
        CORRECTIONS_FILE,
        "text/csv",
        use_container_width=True
    )
    
    # Apply corrections
    st.sidebar.markdown("---")
    if st.sidebar.button("🔄 Apply Corrections to Dataset", use_container_width=True, type="primary"):
        df_corrected = df.copy()
        
        # Apply corrections
        for _, corr in corrections.iterrows():
            df_corrected.loc[corr['row_index'], 'label'] = corr['new_label']
        
        # Recalculate match column
        df_corrected['match'] = df_corrected['label'] == df_corrected['predicted_label']
        
        # Save
        df_corrected.to_parquet(CORRECTED_DATA_FILE)
        
        st.sidebar.success(f"✅ Saved to: {CORRECTED_DATA_FILE}")
        st.sidebar.info(f"Applied {len(corrections)} corrections")
        
        # Show new accuracy
        new_accuracy = (df_corrected['match'].sum() / len(df_corrected)) * 100
        st.sidebar.metric("New Accuracy", f"{new_accuracy:.2f}%")

else:
    st.sidebar.info("No corrections made yet")

# Help
st.sidebar.markdown("---")
st.sidebar.markdown("### 💡 Tips")
st.sidebar.markdown("""
**Is it 'tldr'?**
✅ Technical explanations
✅ Model/algorithm details
✅ Research summaries
✅ Code, benchmarks, metrics

**Is it 'other'?**
❌ Just a link, no explanation
❌ Memes, jokes, casual chat
❌ Personal updates
❌ Event announcements
""")

