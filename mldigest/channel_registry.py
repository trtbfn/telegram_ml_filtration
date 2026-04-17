# -*- coding: utf-8 -*-
"""
Sync channel list from scrape_tme_parquet.py into the database.

Usage:
    python channel_registry.py

Loads channels from CHANNELS list and inserts them into the channels table.
"""
import sqlite3
from pathlib import Path
from scrape_tme_parquet import CHANNELS

DB_PATH = Path("ml_feed.db")


def sync_channels():
    """Load channels from CHANNELS list into the database."""
    conn = sqlite3.connect(DB_PATH, timeout=5.0)
    cur = conn.cursor()
    
    added_count = 0
    for channel_name in CHANNELS:
        # Ensure channel name starts with @
        if not channel_name.startswith("@"):
            channel_name = f"@{channel_name}"
        
        try:
            cur.execute("INSERT OR IGNORE INTO channels (name) VALUES (?);", (channel_name,))
            if cur.rowcount > 0:
                added_count += 1
        except sqlite3.Error as e:
            print(f"Error inserting channel {channel_name}: {e}")
    
    conn.commit()
    
    # Get total count
    cur.execute("SELECT COUNT(*) FROM channels;")
    total_count = cur.fetchone()[0]
    
    conn.close()
    print(f"Synced {added_count} new channels. Total channels in DB: {total_count}")


if __name__ == "__main__":
    sync_channels()
