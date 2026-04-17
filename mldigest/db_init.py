# -*- coding: utf-8 -*-
"""
Initialize SQLite database with all required tables for ML Telegram Feed system.

Usage:
    python db_init.py

Creates ml_feed.db with tables: channels, posts, subscribers, feedback
"""
import sqlite3
from pathlib import Path

DB_PATH = Path("ml_feed.db")


def init_database():
    """Create SQLite database and all tables."""
    conn = sqlite3.connect(DB_PATH, timeout=5.0)
    cur = conn.cursor()
    
    # Enable WAL mode for better concurrency
    cur.execute("PRAGMA journal_mode=WAL;")
    
    # Create channels table
    cur.execute("""
        CREATE TABLE IF NOT EXISTS channels(
            id    INTEGER PRIMARY KEY AUTOINCREMENT,
            name  TEXT UNIQUE NOT NULL          -- '@channelname'
        );
    """)
    
    # Create posts table
    cur.execute("""
        CREATE TABLE IF NOT EXISTS posts(
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            channel_id       INTEGER NOT NULL,
            telegram_post_id TEXT NOT NULL,     -- message ID in the channel
            link             TEXT NOT NULL,     -- 'https://t.me/<channel>/<post_id>'
            model_class      TEXT,              -- 'tldr' | 'other'
            classified_at    DATETIME,          -- when the model classified it
            UNIQUE(channel_id, telegram_post_id),
            FOREIGN KEY (channel_id) REFERENCES channels(id)
        );
    """)
    
    # Create subscribers table
    cur.execute("""
        CREATE TABLE IF NOT EXISTS subscribers(
            chat_id  INTEGER PRIMARY KEY        -- Telegram chat ID
        );
    """)
    
    # Create feedback table
    cur.execute("""
        CREATE TABLE IF NOT EXISTS feedback(
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id    INTEGER NOT NULL,
            post_id    INTEGER NOT NULL,
            label      TEXT NOT NULL,          -- 'tldr' | 'other'
            created_at DATETIME NOT NULL,
            UNIQUE(chat_id, post_id),
            FOREIGN KEY (chat_id) REFERENCES subscribers(chat_id),
            FOREIGN KEY (post_id) REFERENCES posts(id)
        );
    """)
    
    # Create indexes for better query performance
    cur.execute("CREATE INDEX IF NOT EXISTS idx_posts_channel_id ON posts(channel_id);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_posts_model_class ON posts(model_class);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_posts_classified_at ON posts(classified_at);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_feedback_post_id ON feedback(post_id);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_feedback_chat_id ON feedback(chat_id);")
    
    conn.commit()
    conn.close()
    print(f"Database initialized: {DB_PATH.absolute()}")


if __name__ == "__main__":
    init_database()
