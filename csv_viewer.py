import streamlit as st
import pandas as pd
import os

# Page config
st.set_page_config(
    page_title="CSV Viewer - Telegram ML Posts",
    page_icon="📊",
    layout="wide"
)

# Title
st.title("📊 CSV Data Viewer")
st.markdown("Browse and analyze your Telegram ML datasets")

# File selector
csv_files = [f for f in os.listdir('.') if f.endswith('.csv')]
csv_files.sort()

if len(csv_files) == 0:
    st.error("No CSV files found in the current directory")
    st.stop()

selected_file = st.selectbox("Select CSV file to view:", csv_files)

# Load data
@st.cache_data
def load_data(filename):
    return pd.read_csv(filename)

df = load_data(selected_file)

# Show basic info
st.markdown("---")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Total Rows", len(df))
with col2:
    st.metric("Total Columns", len(df.columns))
with col3:
    st.write("**File:**", selected_file)

# Tabs for different views
tab1, tab2, tab3, tab4 = st.tabs(["📄 Browse Posts", "📊 Statistics", "🔍 Search", "📋 Raw Data"])

with tab1:
    st.subheader("Browse Posts")
    
    # Filters in sidebar
    st.sidebar.header("Filters")
    
    # Column-based filters
    if 'channel' in df.columns:
        channels = ['All'] + sorted(df['channel'].dropna().unique().tolist())
        selected_channel = st.sidebar.selectbox("Channel", channels)
        if selected_channel != 'All':
            df = df[df['channel'] == selected_channel]
    
    if 'label' in df.columns:
        labels = ['All'] + sorted(df['label'].dropna().unique().tolist())
        selected_label = st.sidebar.selectbox("Label", labels)
        if selected_label != 'All':
            df = df[df['label'] == selected_label]
    
    if 'predicted_label' in df.columns:
        pred_labels = ['All'] + sorted(df['predicted_label'].dropna().unique().tolist())
        selected_pred = st.sidebar.selectbox("Predicted Label", pred_labels)
        if selected_pred != 'All':
            df = df[df['predicted_label'] == selected_pred]
    
    # Show mismatches only
    if 'label' in df.columns and 'predicted_label' in df.columns:
        show_mismatches = st.sidebar.checkbox("Show only mismatches")
        if show_mismatches:
            df = df[df['label'] != df['predicted_label']]
    
    # Length filter if content_length exists
    if 'content_length' in df.columns:
        min_len = int(df['content_length'].min())
        max_len = int(df['content_length'].max())
        length_range = st.sidebar.slider("Content Length", min_len, max_len, (min_len, max_len))
        df = df[(df['content_length'] >= length_range[0]) & (df['content_length'] <= length_range[1])]
    elif 'html_unwrapped' in df.columns:
        # Calculate on the fly
        df['temp_length'] = df['html_unwrapped'].fillna('').str.len()
        min_len = int(df['temp_length'].min())
        max_len = int(df['temp_length'].max())
        length_range = st.sidebar.slider("Content Length", min_len, max_len, (min_len, max_len))
        df = df[(df['temp_length'] >= length_range[0]) & (df['temp_length'] <= length_range[1])]
    
    # Sort options
    sort_cols = [col for col in df.columns if col in ['content_length', 'post_id', 'channel', 'dt_utc', 'views']]
    if sort_cols:
        sort_by = st.sidebar.selectbox("Sort by", sort_cols)
        sort_order = st.sidebar.radio("Order", ["Ascending", "Descending"])
        df = df.sort_values(sort_by, ascending=(sort_order == "Ascending"))
    
    df = df.reset_index(drop=True)
    
    st.write(f"**Showing {len(df)} posts**")
    
    if len(df) > 0:
        # Navigation
        if 'current_idx' not in st.session_state:
            st.session_state.current_idx = 0
        
        if st.session_state.current_idx >= len(df):
            st.session_state.current_idx = 0
        
        col1, col2, col3, col4, col5 = st.columns([1, 1, 2, 1, 1])
        
        with col1:
            if st.button("⏮️ First", use_container_width=True):
                st.session_state.current_idx = 0
                st.rerun()
        
        with col2:
            if st.button("◀️ Previous", use_container_width=True):
                if st.session_state.current_idx > 0:
                    st.session_state.current_idx -= 1
                    st.rerun()
        
        with col3:
            jump_to = st.number_input(
                f"Post # (1-{len(df)})",
                min_value=1,
                max_value=len(df),
                value=st.session_state.current_idx + 1
            )
            if jump_to - 1 != st.session_state.current_idx:
                st.session_state.current_idx = jump_to - 1
                st.rerun()
        
        with col4:
            if st.button("Next ▶️", use_container_width=True):
                if st.session_state.current_idx < len(df) - 1:
                    st.session_state.current_idx += 1
                    st.rerun()
        
        with col5:
            if st.button("Last ⏭️", use_container_width=True):
                st.session_state.current_idx = len(df) - 1
                st.rerun()
        
        st.markdown("---")
        
        # Display current post
        current_post = df.iloc[st.session_state.current_idx]
        
        st.subheader(f"Post {st.session_state.current_idx + 1} of {len(df)}")
        
        # Metadata
        meta_cols = st.columns(4)
        col_idx = 0
        for col in ['channel', 'post_id', 'dt_utc', 'views']:
            if col in current_post.index and pd.notna(current_post[col]):
                with meta_cols[col_idx % 4]:
                    st.write(f"**{col.replace('_', ' ').title()}:**", current_post[col])
                    col_idx += 1
        
        # Labels
        if 'label' in current_post.index or 'predicted_label' in current_post.index:
            st.markdown("### 🏷️ Labels")
            label_cols = st.columns(3)
            
            with label_cols[0]:
                if 'label' in current_post.index:
                    st.info(f"**Manual Label:** {current_post['label']}")
            
            with label_cols[1]:
                if 'predicted_label' in current_post.index:
                    st.success(f"**Predicted Label:** {current_post['predicted_label']}")
            
            with label_cols[2]:
                if 'label' in current_post.index and 'predicted_label' in current_post.index:
                    match = current_post['label'] == current_post['predicted_label']
                    if match:
                        st.success("✅ **Match**")
                    else:
                        st.error("❌ **Mismatch**")
        
        # Content
        st.markdown("### 📄 Content")
        
        if 'html_unwrapped' in current_post.index:
            content = current_post['html_unwrapped'] if pd.notna(current_post['html_unwrapped']) else '[EMPTY]'
            st.write(content)
            st.caption(f"Length: {len(content)} characters")
        
        # URL
        if 'post_url' in current_post.index and pd.notna(current_post['post_url']):
            st.markdown(f"**[🔗 View Original Post]({current_post['post_url']})**")
        
        # Expandable sections
        with st.expander("🔖 HTML Content"):
            if 'content_html' in current_post.index:
                st.code(current_post['content_html'], language='html')
        
        with st.expander("📊 All Fields"):
            st.json(current_post.to_dict())

with tab2:
    st.subheader("Statistics")
    
    # Reload full data for statistics
    df_full = load_data(selected_file)
    
    # Column statistics
    st.markdown("### Column Information")
    col_info = pd.DataFrame({
        'Column': df_full.columns,
        'Non-Null Count': [df_full[col].notna().sum() for col in df_full.columns],
        'Null Count': [df_full[col].isna().sum() for col in df_full.columns],
        'Data Type': [str(df_full[col].dtype) for col in df_full.columns]
    })
    st.dataframe(col_info, use_container_width=True, hide_index=True)
    
    # Label distribution
    if 'label' in df_full.columns:
        st.markdown("### Label Distribution")
        label_dist = df_full['label'].value_counts()
        col1, col2 = st.columns(2)
        with col1:
            st.dataframe(label_dist)
        with col2:
            st.bar_chart(label_dist)
    
    # Predicted label distribution
    if 'predicted_label' in df_full.columns:
        st.markdown("### Predicted Label Distribution")
        pred_dist = df_full['predicted_label'].value_counts()
        col1, col2 = st.columns(2)
        with col1:
            st.dataframe(pred_dist)
        with col2:
            st.bar_chart(pred_dist)
    
    # Confusion matrix
    if 'label' in df_full.columns and 'predicted_label' in df_full.columns:
        st.markdown("### Confusion Matrix")
        confusion = pd.crosstab(
            df_full['label'],
            df_full['predicted_label'],
            rownames=['Actual'],
            colnames=['Predicted'],
            margins=True
        )
        st.dataframe(confusion)
    
    # Channel statistics
    if 'channel' in df_full.columns:
        st.markdown("### Top Channels")
        channel_counts = df_full['channel'].value_counts().head(20)
        col1, col2 = st.columns(2)
        with col1:
            st.dataframe(channel_counts)
        with col2:
            st.bar_chart(channel_counts)

with tab3:
    st.subheader("Search")
    
    df_full = load_data(selected_file)
    
    search_term = st.text_input("Search in content (case-insensitive)")
    
    if search_term:
        # Search in html_unwrapped if available
        if 'html_unwrapped' in df_full.columns:
            mask = df_full['html_unwrapped'].fillna('').str.contains(search_term, case=False, na=False)
            results = df_full[mask]
            
            st.write(f"Found {len(results)} matching posts")
            
            if len(results) > 0:
                # Show results
                for idx, row in results.head(50).iterrows():
                    with st.expander(f"{row.get('channel', 'N/A')} - Post {row.get('post_id', 'N/A')}"):
                        content = row.get('html_unwrapped', '')
                        st.write(content[:500] + ('...' if len(content) > 500 else ''))
                        if 'post_url' in row.index and pd.notna(row['post_url']):
                            st.markdown(f"[View Original]({row['post_url']})")
                
                if len(results) > 50:
                    st.info(f"Showing first 50 of {len(results)} results")

with tab4:
    st.subheader("Raw Data Table")
    
    df_full = load_data(selected_file)
    
    # Column selector
    all_columns = df_full.columns.tolist()
    default_cols = [col for col in ['channel', 'post_id', 'label', 'predicted_label', 'html_unwrapped'] if col in all_columns]
    if not default_cols:
        default_cols = all_columns[:5]
    
    selected_columns = st.multiselect(
        "Select columns to display",
        all_columns,
        default=default_cols
    )
    
    if selected_columns:
        st.dataframe(
            df_full[selected_columns],
            use_container_width=True,
            height=600
        )
        
        # Download button
        csv = df_full[selected_columns].to_csv(index=False)
        st.download_button(
            "📥 Download Filtered Data",
            csv,
            f"filtered_{selected_file}",
            "text/csv"
        )


