import streamlit as st
import pandas as pd
import os

# Page config
st.set_page_config(
    page_title="Relabel False TLDRs",
    page_icon="✏️",
    layout="wide"
)

# File to save corrections
CORRECTIONS_FILE = 'label_corrections.csv'

# Load data
@st.cache_data
def load_predictions():
    return pd.read_csv('labeled_posts_with_predictions.csv')

# Load or create corrections file
def load_corrections():
    if os.path.exists(CORRECTIONS_FILE):
        return pd.read_csv(CORRECTIONS_FILE)
    else:
        return pd.DataFrame(columns=['index', 'channel', 'post_id', 'original_label', 'new_label', 'corrected_by', 'timestamp'])

def save_correction(idx, channel, post_id, original_label, new_label):
    corrections = load_corrections()
    
    # Remove existing correction for this post if any
    corrections = corrections[corrections['index'] != idx]
    
    # Add new correction
    new_row = pd.DataFrame([{
        'index': idx,
        'channel': channel,
        'post_id': post_id,
        'original_label': original_label,
        'new_label': new_label,
        'corrected_by': 'manual',
        'timestamp': pd.Timestamp.now()
    }])
    
    corrections = pd.concat([corrections, new_row], ignore_index=True)
    corrections.to_csv(CORRECTIONS_FILE, index=False)
    return corrections

# Title
st.title("✏️ Relabel False TLDR Posts")
st.markdown("Review posts labeled as 'tldr' and decide if they should be 'tldr' or 'other'")

# Load data
df = load_predictions()
corrections = load_corrections()

# Sidebar - Filter options
st.sidebar.header("Filter Posts")

filter_type = st.sidebar.radio(
    "Show posts:",
    [
        "Mismatches Only (Manual: tldr, Model: other)",
        "All manual 'tldr' labels",
        "Short manual 'tldr' (< 300 chars)",
        "Already corrected posts"
    ]
)

# Apply filter
if filter_type == "Mismatches Only (Manual: tldr, Model: other)":
    filtered_df = df[(df['label'] == 'tldr') & (df['predicted_label'] == 'other')].copy()
    st.sidebar.info(f"📊 {len(filtered_df)} mismatched posts")
elif filter_type == "All manual 'tldr' labels":
    filtered_df = df[df['label'] == 'tldr'].copy()
    st.sidebar.info(f"📊 {len(filtered_df)} tldr posts")
elif filter_type == "Short manual 'tldr' (< 300 chars)":
    df['content_length'] = df['html_unwrapped'].fillna('').str.len()
    filtered_df = df[(df['label'] == 'tldr') & (df['content_length'] < 300)].copy()
    st.sidebar.info(f"📊 {len(filtered_df)} short tldr posts")
else:  # Already corrected
    if len(corrections) > 0:
        corrected_indices = corrections['index'].tolist()
        filtered_df = df[df.index.isin(corrected_indices)].copy()
        st.sidebar.info(f"📊 {len(filtered_df)} corrected posts")
    else:
        filtered_df = pd.DataFrame()
        st.sidebar.warning("No corrections yet")

# Channel filter
if len(filtered_df) > 0:
    channels = ['All'] + sorted(filtered_df['channel'].dropna().unique().tolist())
    selected_channel = st.sidebar.selectbox("Channel", channels)
    if selected_channel != 'All':
        filtered_df = filtered_df[filtered_df['channel'] == selected_channel]

# Calculate content length if not exists
if len(filtered_df) > 0 and 'content_length' not in filtered_df.columns:
    filtered_df['content_length'] = filtered_df['html_unwrapped'].fillna('').str.len()

# Sort options
if len(filtered_df) > 0:
    sort_by = st.sidebar.selectbox(
        "Sort by",
        ["Content Length (Shortest)", "Content Length (Longest)", "Channel Name"]
    )
    
    if sort_by == "Content Length (Shortest)":
        filtered_df = filtered_df.sort_values('content_length', ascending=True)
    elif sort_by == "Content Length (Longest)":
        filtered_df = filtered_df.sort_values('content_length', ascending=False)
    elif sort_by == "Channel Name":
        filtered_df = filtered_df.sort_values('channel', ascending=True)

filtered_df = filtered_df.reset_index(drop=False)  # Keep original index

# Statistics
st.markdown("---")
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Posts to Review", len(filtered_df))
with col2:
    st.metric("Corrections Made", len(corrections))
with col3:
    if len(filtered_df) > 0:
        st.metric("Avg Length", f"{filtered_df['content_length'].mean():.0f} chars")
with col4:
    if len(corrections) > 0:
        changed_to_other = len(corrections[corrections['new_label'] == 'other'])
        st.metric("Changed to 'other'", changed_to_other)

st.markdown("---")

# Navigation
if len(filtered_df) > 0:
    # Initialize session state
    if 'relabel_idx' not in st.session_state:
        st.session_state.relabel_idx = 0
    
    # Ensure valid index
    if st.session_state.relabel_idx >= len(filtered_df):
        st.session_state.relabel_idx = 0
    
    # Navigation controls
    col1, col2, col3, col4, col5 = st.columns([1, 1, 2, 1, 1])
    
    with col1:
        if st.button("⏮️ First", use_container_width=True):
            st.session_state.relabel_idx = 0
            st.rerun()
    
    with col2:
        if st.button("◀️ Previous", use_container_width=True):
            if st.session_state.relabel_idx > 0:
                st.session_state.relabel_idx -= 1
                st.rerun()
    
    with col3:
        jump_to = st.number_input(
            f"Post # (1-{len(filtered_df)})",
            min_value=1,
            max_value=len(filtered_df),
            value=st.session_state.relabel_idx + 1,
            key="jump"
        )
        if jump_to - 1 != st.session_state.relabel_idx:
            st.session_state.relabel_idx = jump_to - 1
            st.rerun()
    
    with col4:
        if st.button("Next ▶️", use_container_width=True):
            if st.session_state.relabel_idx < len(filtered_df) - 1:
                st.session_state.relabel_idx += 1
                st.rerun()
    
    with col5:
        if st.button("Last ⏭️", use_container_width=True):
            st.session_state.relabel_idx = len(filtered_df) - 1
            st.rerun()
    
    st.markdown("---")
    
    # Get current post
    current_row = filtered_df.iloc[st.session_state.relabel_idx]
    original_idx = current_row['index']
    
    st.subheader(f"Post {st.session_state.relabel_idx + 1} of {len(filtered_df)}")
    
    # Post metadata
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.write("**Channel:**", current_row['channel'])
    with col2:
        st.write("**Post ID:**", int(current_row['post_id']) if pd.notna(current_row['post_id']) else 'N/A')
    with col3:
        st.write("**Length:**", f"{int(current_row['content_length'])} chars")
    with col4:
        if pd.notna(current_row.get('post_url')):
            st.markdown(f"**[View Original]({current_row['post_url']})**")
    
    # Current labels
    st.markdown("### 🏷️ Labels")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info(f"**Manual Label:**\n# {current_row['label']}")
    
    with col2:
        st.warning(f"**Model Predicted:**\n# {current_row['predicted_label']}")
    
    with col3:
        # Check if already corrected
        existing_correction = corrections[corrections['index'] == original_idx]
        if len(existing_correction) > 0:
            st.success(f"**Your Correction:**\n# {existing_correction.iloc[0]['new_label']}")
        else:
            st.write("**Your Correction:**\n# _Not yet corrected_")
    
    # Content display
    st.markdown("### 📄 Post Content")
    
    content = current_row['html_unwrapped'] if pd.notna(current_row['html_unwrapped']) else '[EMPTY]'
    
    # Display content in a box
    st.markdown("#### Plain Text:")
    st.text_area("", content, height=200, key=f"content_{original_idx}", label_visibility="collapsed")
    
    # HTML rendered view
    with st.expander("👁️ View Rendered HTML"):
        if pd.notna(current_row.get('content_html')):
            st.markdown(current_row['content_html'], unsafe_allow_html=True)
    
    # Relabeling section
    st.markdown("---")
    st.markdown("### ✏️ Relabel This Post")
    
    col1, col2, col3, col4 = st.columns([2, 2, 2, 1])
    
    with col1:
        if st.button("✅ Keep as 'tldr'", use_container_width=True, type="primary"):
            save_correction(original_idx, current_row['channel'], current_row['post_id'], 
                          current_row['label'], 'tldr')
            st.success("Confirmed as 'tldr'")
            st.balloons()
            # Auto-advance
            if st.session_state.relabel_idx < len(filtered_df) - 1:
                st.session_state.relabel_idx += 1
            st.rerun()
    
    with col2:
        if st.button("❌ Change to 'other'", use_container_width=True, type="secondary"):
            save_correction(original_idx, current_row['channel'], current_row['post_id'], 
                          current_row['label'], 'other')
            st.success("Changed to 'other'")
            # Auto-advance
            if st.session_state.relabel_idx < len(filtered_df) - 1:
                st.session_state.relabel_idx += 1
            st.rerun()
    
    with col3:
        if st.button("⏭️ Skip for now", use_container_width=True):
            if st.session_state.relabel_idx < len(filtered_df) - 1:
                st.session_state.relabel_idx += 1
                st.rerun()
    
    with col4:
        # Undo correction if exists
        if len(existing_correction) > 0:
            if st.button("↩️ Undo", use_container_width=True):
                corrections_updated = corrections[corrections['index'] != original_idx]
                corrections_updated.to_csv(CORRECTIONS_FILE, index=False)
                st.rerun()
    
    # Progress bar
    st.markdown("---")
    progress = (st.session_state.relabel_idx + 1) / len(filtered_df)
    st.progress(progress)
    st.caption(f"Progress: {st.session_state.relabel_idx + 1}/{len(filtered_df)} ({progress*100:.1f}%)")

else:
    st.warning("No posts to review with current filters")

# Sidebar - Export corrections
st.sidebar.markdown("---")
st.sidebar.subheader("📥 Export Corrections")

if len(corrections) > 0:
    st.sidebar.write(f"**Total corrections:** {len(corrections)}")
    
    # Summary of changes
    changes_summary = corrections['new_label'].value_counts()
    st.sidebar.write("**Summary:**")
    for label, count in changes_summary.items():
        st.sidebar.write(f"- {label}: {count}")
    
    # Download button
    csv = corrections.to_csv(index=False)
    st.sidebar.download_button(
        "📥 Download Corrections CSV",
        csv,
        CORRECTIONS_FILE,
        "text/csv",
        use_container_width=True
    )
    
    # Apply corrections button
    if st.sidebar.button("🔄 Apply Corrections to Dataset", use_container_width=True):
        # Load original data
        df_corrected = df.copy()
        
        # Apply each correction
        for _, correction in corrections.iterrows():
            idx = correction['index']
            new_label = correction['new_label']
            df_corrected.loc[idx, 'label'] = new_label
        
        # Save corrected dataset
        output_file = 'labeled_posts_corrected.csv'
        df_corrected.to_csv(output_file, index=False)
        
        st.sidebar.success(f"✅ Saved corrected dataset to: {output_file}")
        st.sidebar.info(f"Applied {len(corrections)} corrections")
else:
    st.sidebar.info("No corrections made yet")

# Keyboard shortcuts help
st.sidebar.markdown("---")
st.sidebar.markdown("### ⌨️ Tips")
st.sidebar.markdown("""
- Click buttons to navigate
- Review content carefully
- Use 'Skip' if unsure
- 'Undo' removes your correction
- Export when done
""")

