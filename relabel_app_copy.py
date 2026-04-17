import streamlit as st
import pandas as pd
import sqlite3
import os
import json
from datetime import datetime
from collections import deque
import random

# Page config
st.set_page_config(
    page_title="Relabel False TLDRs",
    page_icon="✏️",
    layout="wide"
)

# Database configuration
DB_FILE = 'relabel_app.db'
UNDO_HISTORY_SIZE = 20

# Initialize database connection
@st.cache_resource
def get_db_connection():
    """Get SQLite database connection"""
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def migrate_database():
    """Migrate database schema if needed"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Check if reactions_json column exists
    cursor.execute("PRAGMA table_info(posts)")
    columns = [row[1] for row in cursor.fetchall()]
    
    if 'reactions_json' not in columns:
        try:
            cursor.execute('ALTER TABLE posts ADD COLUMN reactions_json TEXT')
            conn.commit()
        except sqlite3.OperationalError:
            pass  # Column might already exist

def init_database():
    """Initialize database tables"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Posts table - stores all posts with their labels
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS posts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            original_index INTEGER,
            channel TEXT,
            post_id INTEGER,
            post_url TEXT,
            dt_utc TEXT,
            views REAL,
            reactions_json TEXT,
            content_html TEXT,
            html_unwrapped TEXT,
            label TEXT,
            predicted_label TEXT,
            raw_response TEXT,
            classification_timestamp TEXT,
            was_truncated INTEGER,
            sampled INTEGER DEFAULT 0,
            sampled_at TEXT,
            content_length INTEGER,
            UNIQUE(original_index, channel, post_id)
        )
    ''')
    
    # Corrections table - stores label corrections
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS corrections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            post_id INTEGER,
            original_label TEXT,
            new_label TEXT,
            corrected_by TEXT DEFAULT 'manual',
            timestamp TEXT,
            FOREIGN KEY (post_id) REFERENCES posts(id)
        )
    ''')
    
    # Undo history table - stores last N actions for undo
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS undo_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            action_type TEXT,
            post_id INTEGER,
            original_label TEXT,
            new_label TEXT,
            timestamp TEXT,
            FOREIGN KEY (post_id) REFERENCES posts(id)
        )
    ''')
    
    # Create indexes for performance
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_posts_sampled ON posts(sampled)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_posts_label ON posts(label)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_corrections_post_id ON corrections(post_id)')
    
    conn.commit()
    
    # Run migrations
    migrate_database()
    
    return conn

def load_data_to_db(input_file, filter_predicted_tldr=True):
    """Load data from CSV or Parquet into database
    
    Args:
        input_file: Path to CSV or Parquet file
        filter_predicted_tldr: If True, only load posts where predicted_label == 'tldr'
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Check if data already loaded
    cursor.execute('SELECT COUNT(*) FROM posts')
    count = cursor.fetchone()[0]
    if count > 0:
        return {'loaded': False, 'reason': 'already_loaded', 'existing_count': count}
    
    # Load data
    if input_file.endswith('.parquet'):
        df = pd.read_parquet(input_file)
    else:
        df = pd.read_csv(input_file)
    
    # Filter for predicted_label == 'tldr' if requested
    initial_count = len(df)
    if filter_predicted_tldr and 'predicted_label' in df.columns:
        df = df[df['predicted_label'] == 'tldr'].copy()
        filtered_count = len(df)
        if filtered_count == 0:
            raise ValueError(f"No posts with predicted_label='tldr' found in file. Total posts: {initial_count}")
    else:
        filtered_count = initial_count
    
    # Detect content column
    content_column = None
    content_candidates = ['html_unwrapped', 'content_html', 'text', 'message', 'content', 'post', 'body']
    for col in content_candidates:
        if col in df.columns:
            content_column = col
            break
    
    if content_column is None:
        raise ValueError(f"Could not find content column. Available: {df.columns.tolist()}")
    
    # Calculate content length
    if 'content_length' not in df.columns:
        df['content_length'] = df[content_column].fillna('').str.len()
    
    # Reset index to get original_index
    df = df.reset_index()
    
    # Insert data into database
    for idx, row in df.iterrows():
        # Handle was_truncated (can be bool or int)
        was_truncated = row.get('was_truncated', False)
        if isinstance(was_truncated, bool):
            was_truncated_int = 1 if was_truncated else 0
        else:
            was_truncated_int = int(was_truncated) if pd.notna(was_truncated) else 0
        
        # Handle views (can be float64)
        views_val = row.get('views')
        if pd.notna(views_val):
            views_val = float(views_val) if isinstance(views_val, (int, float)) else None
        else:
            views_val = None
        
        # Handle reactions_json (convert to string if dict/list)
        reactions_json = row.get('reactions_json')
        if reactions_json is not None and not isinstance(reactions_json, str):
            if pd.notna(reactions_json):
                reactions_json = json.dumps(reactions_json) if isinstance(reactions_json, (dict, list)) else str(reactions_json)
            else:
                reactions_json = None
        
        cursor.execute('''
            INSERT OR IGNORE INTO posts (
                original_index, channel, post_id, post_url, dt_utc, views,
                reactions_json, content_html, html_unwrapped, label, predicted_label,
                raw_response, classification_timestamp, was_truncated,
                content_length
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            int(row.get('index', idx)),
            row.get('channel'),
            int(row['post_id']) if pd.notna(row.get('post_id')) else None,
            row.get('post_url'),
            row.get('dt_utc'),
            views_val,
            reactions_json,
            row.get('content_html'),
            row.get('html_unwrapped'),
            row.get('label'),  # May be None if column doesn't exist
            row.get('predicted_label'),
            row.get('raw_response'),
            row.get('classification_timestamp'),
            was_truncated_int,
            int(row['content_length']) if pd.notna(row.get('content_length')) else 0
        ))
    
    conn.commit()
    return {
        'loaded': True, 
        'count': len(df),
        'initial_count': initial_count,
        'filtered_count': filtered_count,
        'was_filtered': filter_predicted_tldr and initial_count != filtered_count
    }

def get_random_unsampled_post(filter_type='all', channel='All'):
    """Get a random post that hasn't been sampled yet"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Build query based on filter type
    if filter_type == "Mismatches Only (Manual: tldr, Model: other)":
        where_clause = "WHERE (label = 'tldr' OR label IS NULL) AND predicted_label = 'other' AND sampled = 0"
    elif filter_type == "All manual 'tldr' labels":
        where_clause = "WHERE (label = 'tldr' OR label IS NULL) AND sampled = 0"
    elif filter_type == "Short posts (< 300 chars)":
        where_clause = "WHERE content_length < 300 AND sampled = 0"
    elif filter_type == "Predicted 'tldr' only":
        where_clause = "WHERE predicted_label = 'tldr' AND sampled = 0"
    elif filter_type == "Predicted 'other' only":
        where_clause = "WHERE predicted_label = 'other' AND sampled = 0"
    else:
        where_clause = "WHERE sampled = 0"
    
    # Add channel filter
    if channel != 'All':
        where_clause += " AND channel = ?"
        cursor.execute(f'SELECT id FROM posts {where_clause} ORDER BY RANDOM() LIMIT 1', (channel,))
    else:
        cursor.execute(f'SELECT id FROM posts {where_clause} ORDER BY RANDOM() LIMIT 1')
    
    result = cursor.fetchone()
    if result:
        return result[0]
    return None

def mark_post_as_sampled(post_db_id):
    """Mark a post as sampled"""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        UPDATE posts 
        SET sampled = 1, sampled_at = ?
        WHERE id = ?
    ''', (datetime.now().isoformat(), post_db_id))
    conn.commit()

def get_post_by_id(post_db_id):
    """Get a post by database ID"""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM posts WHERE id = ?', (post_db_id,))
    row = cursor.fetchone()
    if row:
        return dict(row)
    return None

def save_correction(post_db_id, original_label, new_label):
    """Save a correction and add to undo history"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Remove existing correction if any
    cursor.execute('DELETE FROM corrections WHERE post_id = ?', (post_db_id,))
    
    # Add new correction
    cursor.execute('''
        INSERT INTO corrections (post_id, original_label, new_label, corrected_by, timestamp)
        VALUES (?, ?, ?, ?, ?)
    ''', (post_db_id, original_label, new_label, 'manual', datetime.now().isoformat()))
    
    # Add to undo history
    cursor.execute('''
        INSERT INTO undo_history (action_type, post_id, original_label, new_label, timestamp)
        VALUES (?, ?, ?, ?, ?)
    ''', ('correction', post_db_id, original_label, new_label, datetime.now().isoformat()))
    
    # Keep only last N undo actions
    cursor.execute('''
        DELETE FROM undo_history 
        WHERE id NOT IN (
            SELECT id FROM undo_history 
            ORDER BY timestamp DESC 
            LIMIT ?
        )
    ''', (UNDO_HISTORY_SIZE,))
    
    conn.commit()

def get_correction(post_db_id):
    """Get correction for a post"""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM corrections WHERE post_id = ?', (post_db_id,))
    row = cursor.fetchone()
    if row:
        return dict(row)
    return None

def get_undo_history():
    """Get undo history (last N actions)"""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        SELECT uh.*, p.channel, p.post_id as original_post_id
        FROM undo_history uh
        JOIN posts p ON uh.post_id = p.id
        ORDER BY uh.timestamp DESC
        LIMIT ?
    ''', (UNDO_HISTORY_SIZE,))
    return [dict(row) for row in cursor.fetchall()]

def undo_last_action():
    """Undo the last action"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Get last action
    cursor.execute('SELECT * FROM undo_history ORDER BY timestamp DESC LIMIT 1')
    row = cursor.fetchone()
    if not row:
        return False
    
    action = dict(row)
    post_db_id = action['post_id']
    
    # Remove correction
    cursor.execute('DELETE FROM corrections WHERE post_id = ?', (post_db_id,))
    
    # Remove from undo history
    cursor.execute('DELETE FROM undo_history WHERE id = ?', (action['id'],))
    
    # Unmark as sampled
    cursor.execute('UPDATE posts SET sampled = 0 WHERE id = ?', (post_db_id,))
    
    conn.commit()
    return True

def get_statistics():
    """Get statistics about posts and corrections"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    stats = {}
    
    # Total posts
    cursor.execute('SELECT COUNT(*) FROM posts')
    stats['total_posts'] = cursor.fetchone()[0]
    
    # Sampled posts
    cursor.execute('SELECT COUNT(*) FROM posts WHERE sampled = 1')
    stats['sampled_posts'] = cursor.fetchone()[0]
    
    # Total corrections
    cursor.execute('SELECT COUNT(*) FROM corrections')
    stats['total_corrections'] = cursor.fetchone()[0]
    
    # Corrections by label
    cursor.execute('SELECT new_label, COUNT(*) FROM corrections GROUP BY new_label')
    stats['corrections_by_label'] = dict(cursor.fetchall())
    
    # Posts with corrections (human approved/corrected)
    cursor.execute('SELECT COUNT(DISTINCT post_id) FROM corrections')
    stats['corrected_posts'] = cursor.fetchone()[0]
    
    return stats

# Initialize database
init_database()

# Title
st.title("✏️ Relabel False TLDR Posts")
st.markdown("Review posts labeled as 'tldr' and decide if they should be 'tldr' or 'other'")

# Sidebar - Data loading
st.sidebar.header("📂 Data Management")

# Default file path
DEFAULT_FILE = r'F:\repos\telegram_ml_tldr\02122025_esitmation\posts_labeled.parquet'

# File upload/selection
input_file = st.sidebar.text_input(
    "Input File Path",
    value=DEFAULT_FILE,
    help="Path to CSV or Parquet file (only loads posts with predicted_label='tldr')"
)

# Auto-load on startup if database is empty
conn = get_db_connection()
cursor = conn.cursor()
cursor.execute('SELECT COUNT(*) FROM posts')
post_count = cursor.fetchone()[0]

if post_count == 0 and os.path.exists(DEFAULT_FILE):
    with st.spinner("Auto-loading data (predicted_label='tldr' only)..."):
        try:
            result = load_data_to_db(DEFAULT_FILE, filter_predicted_tldr=True)
            if result.get('loaded'):
                msg = f"✅ Loaded {result['filtered_count']:,} posts"
                if result.get('was_filtered'):
                    msg += f" (filtered from {result['initial_count']:,} total)"
                st.sidebar.success(msg)
                st.rerun()
        except Exception as e:
            st.sidebar.error(f"❌ Auto-load failed: {str(e)}")

if st.sidebar.button("📥 Load Data into Database", use_container_width=True):
    if os.path.exists(input_file):
        with st.spinner("Loading data into database (predicted_label='tldr' only)..."):
            try:
                result = load_data_to_db(input_file, filter_predicted_tldr=True)
                if result.get('loaded'):
                    msg = f"✅ Loaded {result['filtered_count']:,} posts"
                    if result.get('was_filtered'):
                        msg += f" (filtered from {result['initial_count']:,} total)"
                    st.sidebar.success(msg)
                    st.rerun()
                else:
                    if result.get('reason') == 'already_loaded':
                        st.sidebar.info(f"ℹ️ Data already loaded ({result.get('existing_count', 0):,} posts). Use 'Reset Database' to reload.")
                    else:
                        st.sidebar.warning("ℹ️ Data not loaded.")
            except Exception as e:
                st.sidebar.error(f"❌ Error loading data: {str(e)}")
    else:
        st.sidebar.error(f"❌ File not found: {input_file}")

if st.sidebar.button("🔄 Reset Database", use_container_width=True):
    if os.path.exists(DB_FILE):
        os.remove(DB_FILE)
        st.sidebar.success("✅ Database reset!")
        st.rerun()

# Sidebar - Filter options
st.sidebar.markdown("---")
st.sidebar.header("🔍 Filter Posts")

filter_type = st.sidebar.radio(
    "Show posts:",
    [
        "All unsampled posts",
        "Predicted 'tldr' only",
        "Predicted 'other' only",
        "Short posts (< 300 chars)",
        "Mismatches Only (Manual: tldr, Model: other)",
        "All manual 'tldr' labels"
    ]
)

# Get statistics
stats = get_statistics()

# Channel filter
conn = get_db_connection()
cursor = conn.cursor()
cursor.execute("SELECT DISTINCT channel FROM posts WHERE channel IS NOT NULL ORDER BY channel")
channels = ['All'] + [row[0] for row in cursor.fetchall()]
selected_channel = st.sidebar.selectbox("Channel", channels)

# Statistics
st.markdown("---")
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Posts", stats['total_posts'])
with col2:
    st.metric("Corrections Made", stats['total_corrections'])
with col3:
    st.metric("Corrected Posts", stats.get('corrected_posts', 0))
with col4:
    if stats['corrections_by_label']:
        changed_to_other = stats['corrections_by_label'].get('other', 0)
        st.metric("Changed to 'other'", changed_to_other)

st.markdown("---")

# Initialize session state
if 'current_post_id' not in st.session_state:
    st.session_state.current_post_id = None
if 'current_post_data' not in st.session_state:
    st.session_state.current_post_data = None

# Get next post
if st.button("🎲 Get Random Post", use_container_width=True, type="primary"):
    post_db_id = get_random_unsampled_post(filter_type, selected_channel)
    if post_db_id:
        st.session_state.current_post_id = post_db_id
        st.session_state.current_post_data = get_post_by_id(post_db_id)
        mark_post_as_sampled(post_db_id)
        st.rerun()
    else:
        st.warning("No unsampled posts found with current filters!")

# Display current post
if st.session_state.current_post_data:
    current_post = st.session_state.current_post_data
    post_db_id = st.session_state.current_post_id
    
    st.subheader(f"Post ID: {post_db_id}")
    
    # Post metadata
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.write("**Channel:**", current_post.get('channel', 'N/A'))
    with col2:
        st.write("**Post ID:**", int(current_post['post_id']) if current_post.get('post_id') else 'N/A')
    with col3:
        st.write("**Length:**", f"{current_post.get('content_length', 0)} chars")
    with col4:
        if current_post.get('post_url'):
            st.markdown(f"**[View Original]({current_post['post_url']})**")
    
    # Current labels
    st.markdown("### 🏷️ Labels")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        manual_label = current_post.get('label')
        if manual_label:
            st.info(f"**Manual Label:**\n# {manual_label}")
        else:
            st.info("**Manual Label:**\n# _Not labeled_")
    
    with col2:
        predicted_label = current_post.get('predicted_label', 'N/A')
        st.warning(f"**Model Predicted:**\n# {predicted_label}")
    
    with col3:
        correction = get_correction(post_db_id)
        if correction:
            st.success(f"**Your Correction:**\n# {correction['new_label']}")
        else:
            st.write("**Your Correction:**\n# _Not yet corrected_")
    
    # Relabeling section - Place buttons BEFORE content
    st.markdown("---")
    st.markdown("### ✏️ Relabel This Post")
    
    col1, col2, col3, col4 = st.columns([2, 2, 2, 1])
    
    with col1:
        if st.button("✅ Keep as 'tldr'", use_container_width=True, type="primary"):
            # Use predicted_label as original if label is None
            original_label = current_post.get('label') or current_post.get('predicted_label', 'unknown')
            save_correction(post_db_id, original_label, 'tldr')
            
            # Auto-advance to next random post
            next_post_id = get_random_unsampled_post(filter_type, selected_channel)
            if next_post_id:
                st.session_state.current_post_id = next_post_id
                st.session_state.current_post_data = get_post_by_id(next_post_id)
                mark_post_as_sampled(next_post_id)
            else:
                st.session_state.current_post_data = None
                st.session_state.current_post_id = None
                st.warning("No more unsampled posts available!")
            st.rerun()
    
    with col2:
        if st.button("❌ Change to 'other'", use_container_width=True, type="secondary"):
            # Use predicted_label as original if label is None
            original_label = current_post.get('label') or current_post.get('predicted_label', 'unknown')
            save_correction(post_db_id, original_label, 'other')
            
            # Auto-advance to next random post
            next_post_id = get_random_unsampled_post(filter_type, selected_channel)
            if next_post_id:
                st.session_state.current_post_id = next_post_id
                st.session_state.current_post_data = get_post_by_id(next_post_id)
                mark_post_as_sampled(next_post_id)
            else:
                st.session_state.current_post_data = None
                st.session_state.current_post_id = None
                st.warning("No more unsampled posts available!")
            st.rerun()
    
    with col3:
        if st.button("⏭️ Skip (Keep Sampled)", use_container_width=True):
            st.info("Post remains sampled but uncorrected")
            st.session_state.current_post_data = None
            st.session_state.current_post_id = None
            st.rerun()
    
    with col4:
        if correction:
            if st.button("↩️ Undo", use_container_width=True):
                if undo_last_action():
                    st.success("Undone!")
                    st.session_state.current_post_data = get_post_by_id(post_db_id)
                    st.rerun()
                else:
                    st.error("Nothing to undo")
    
    # Content display - Show HTML rendered prominently AFTER buttons
    st.markdown("---")
    st.markdown("### 📄 Post Content")
    
    content_html = current_post.get('content_html')
    content_plain = current_post.get('html_unwrapped') or '[EMPTY]'
    
    # Display HTML rendered view prominently with fixed height and scrollable
    if content_html:
        st.markdown("#### Rendered HTML:")
        # Use a container with border, fixed height, scrollable, and force text color to black
        styled_html = f'''
        <style>
        .post-content-wrapper * {{
            color: #000000 !important;
        }}
        .post-content-wrapper a {{
            color: #0066cc !important;
        }}
        .post-content-wrapper code {{
            color: #000000 !important;
            background-color: #f0f0f0 !important;
        }}
        .post-content-wrapper pre {{
            color: #000000 !important;
            background-color: #f0f0f0 !important;
        }}
        </style>
        <div class="post-content-wrapper" style="border: 1px solid #ddd; padding: 15px; border-radius: 5px; background-color: #f9f9f9; height: 400px; overflow-y: auto; overflow-x: hidden; color: #000000;">
            {content_html}
        </div>
        '''
        st.markdown(styled_html, unsafe_allow_html=True)
    else:
        st.info("No HTML content available")
    
    # Plain text view in expander
    with st.expander("📝 View Plain Text"):
        st.text_area("", content_plain, height=200, key=f"content_{post_db_id}", label_visibility="collapsed")

else:
    st.info("👆 Click 'Get Random Post' to start reviewing posts")

# Sidebar - Undo History
st.sidebar.markdown("---")
st.sidebar.subheader("↩️ Undo History")

undo_history = get_undo_history()
if undo_history:
    st.sidebar.write(f"**Last {len(undo_history)} actions:**")
    for i, action in enumerate(undo_history[:5]):  # Show last 5
        st.sidebar.caption(
            f"{i+1}. {action['action_type']}: "
            f"{action['original_label']} → {action['new_label']} "
            f"({action['channel']})"
        )
    if len(undo_history) > 5:
        st.sidebar.caption(f"... and {len(undo_history) - 5} more")
    
    if st.sidebar.button("↩️ Undo Last Action", use_container_width=True):
        if undo_last_action():
            st.sidebar.success("Undone!")
            st.rerun()
        else:
            st.sidebar.error("Nothing to undo")
else:
    st.sidebar.info("No actions yet")

# Sidebar - Export corrections
st.sidebar.markdown("---")
st.sidebar.subheader("📥 Export Corrections")

if stats['total_corrections'] > 0:
    st.sidebar.write(f"**Total corrections:** {stats['total_corrections']}")
    
    # Summary of changes
    if stats['corrections_by_label']:
        st.sidebar.write("**Summary:**")
        for label, count in stats['corrections_by_label'].items():
            st.sidebar.write(f"- {label}: {count}")
    
    # Export corrections
    conn = get_db_connection()
    corrections_df = pd.read_sql_query('''
        SELECT c.*, p.channel, p.post_id as original_post_id, p.html_unwrapped
        FROM corrections c
        JOIN posts p ON c.post_id = p.id
        ORDER BY c.timestamp DESC
    ''', conn)
    
    csv = corrections_df.to_csv(index=False)
    st.sidebar.download_button(
        "📥 Download Corrections CSV",
        csv,
        'label_corrections.csv',
        "text/csv",
        use_container_width=True
    )
    
    # Apply corrections button
    if st.sidebar.button("🔄 Export Corrected Dataset", use_container_width=True):
        # Get all posts with corrections applied
        conn = get_db_connection()
        df_corrected = pd.read_sql_query('''
            SELECT p.*, 
                   COALESCE(c.new_label, p.label) as corrected_label
            FROM posts p
            LEFT JOIN corrections c ON p.id = c.post_id
        ''', conn)
        
        output_file = 'labeled_posts_corrected.parquet'
        df_corrected.to_parquet(output_file, index=False)
        
        st.sidebar.success(f"✅ Saved to: {output_file}")
        st.sidebar.info(f"Applied {stats['total_corrections']} corrections")
else:
    st.sidebar.info("No corrections made yet")

# Keyboard shortcuts help
st.sidebar.markdown("---")
st.sidebar.markdown("### ⌨️ Tips")
st.sidebar.markdown("""
- Click "Get Random Post" to start reviewing
- Undo history keeps last 20 actions
- Export when done
""")
