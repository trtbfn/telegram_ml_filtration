# -*- coding: utf-8 -*-
"""
Service process: Collector + Classifier Worker

Collector: Scrapes Telegram channels and discovers new posts
Classifier Worker: Classifies posts using a lightweight model (dummy random for now)

Usage:
    python service.py

This is a long-running process that:
1. Periodically scrapes channels for new posts
2. Classifies posts and stores results in the database
"""
import asyncio
import random
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

import httpx
from selectolax.parser import HTMLParser

DB_PATH = Path("ml_feed.db")
COLLECTOR_INTERVAL = 60  # Run collector every 60 seconds (for testing - change to 86400 for production)


def get_db_connection():
    """Get a database connection."""
    return sqlite3.connect(DB_PATH, timeout=5.0)


def dummy_classify(text: str) -> str:
    """
    Dummy classifier that randomly assigns 'tldr' or 'other'.
    
    TODO: Replace with real lightweight model.
    """
    # Random classification for now
    return random.choice(["tldr", "other"])




def parse_post_id_from_url(url: str) -> Optional[int]:
    """Extract post ID from Telegram URL."""
    # URL format: https://t.me/channelname/123
    parts = url.rstrip("/").split("/")
    if len(parts) >= 2:
        try:
            return int(parts[-1])
        except ValueError:
            return None
    return None


async def fetch_channel_page(client: httpx.AsyncClient, channel_name: str, 
                             before: Optional[int] = None) -> Optional[str]:
    """Fetch a page from a Telegram channel."""
    # Remove @ if present
    channel_clean = channel_name.lstrip("@")
    url = f"https://t.me/s/{channel_clean}"
    if before:
        url += f"?before={before}"
    
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/124 Safari/537.36"
        }
        response = await client.get(url, headers=headers, timeout=12.0)
        if response.status_code == 200:
            return response.text
    except Exception as e:
        print(f"Error fetching {channel_name}: {e}")
    return None


def extract_posts_from_html(html: str, channel_name: str) -> List[Dict]:
    """Extract post information from HTML."""
    doc = HTMLParser(html)
    posts = []
    
    for wrap in doc.css(".tgme_widget_message_wrap"):
        msg = wrap.css_first(".tgme_widget_message")
        if not msg:
            continue
        
        # Extract post ID
        dp = msg.attributes.get("data-post") or ""
        post_id = None
        if "/" in dp:
            _, sid = dp.rsplit("/", 1)
            if sid.isdigit():
                post_id = int(sid)
        
        if not post_id:
            # Try to get from link
            link_elem = wrap.css_first(".tgme_widget_message_date a")
            if link_elem and link_elem.attributes.get("href"):
                href = link_elem.attributes["href"]
                post_id = parse_post_id_from_url(href)
        
        if not post_id or post_id < 2:
            continue
        
        # Extract text content from this specific post element
        body = wrap.css_first(".tgme_widget_message_text")
        text = ""
        if body:
            text = body.text(separator=" ", strip=True)
        
        # Build link
        channel_clean = channel_name.lstrip("@")
        link = f"https://t.me/{channel_clean}/{post_id}"
        
        posts.append({
            "telegram_post_id": str(post_id),
            "link": link,
            "text": text,
        })
    
    return posts


async def collector_worker(queue: asyncio.Queue):
    """
    Collector: Scrapes channels and puts new posts into the queue.
    """
    conn = get_db_connection()
    cur = conn.cursor()
    
    # Get all channels
    cur.execute("SELECT id, name FROM channels;")
    channels = cur.fetchall()
    conn.close()
    
    if not channels:
        print("No channels found in database. Run channel_registry.py first.")
        return
    
    print(f"Collector: Found {len(channels)} channels")
    
    async with httpx.AsyncClient(http2=True, timeout=12.0) as client:
        while True:
            try:
                conn = get_db_connection()
                cur = conn.cursor()
                
                for channel_id, channel_name in channels:
                    try:
                        # Fetch recent posts
                        html = await fetch_channel_page(client, channel_name)
                        if not html:
                            continue
                        
                        posts = extract_posts_from_html(html, channel_name)
                        
                        for post in posts:
                            # Insert or ignore if already exists
                            cur.execute("""
                                INSERT OR IGNORE INTO posts(channel_id, telegram_post_id, link)
                                VALUES (?, ?, ?);
                            """, (channel_id, post["telegram_post_id"], post["link"]))
                            
                            # Check if this post was just inserted (not already existed)
                            if cur.rowcount > 0:
                                # Put in queue for classification
                                await queue.put({
                                    "channel_id": channel_id,
                                    "telegram_post_id": post["telegram_post_id"],
                                    "link": post["link"],
                                    "text": post["text"],
                                })
                                print(f"New post queued: {post['link']}")
                        
                        conn.commit()
                        
                        # Small delay between channels
                        await asyncio.sleep(1)
                        
                    except Exception as e:
                        print(f"Error processing channel {channel_name}: {e}")
                        conn.rollback()
                
                conn.close()
                
                # Wait before next collection cycle
                hours = COLLECTOR_INTERVAL / 3600
                print(f"Collector: Sleeping for {hours:.1f} hours ({COLLECTOR_INTERVAL} seconds)...")
                await asyncio.sleep(COLLECTOR_INTERVAL)
                
            except Exception as e:
                print(f"Collector error: {e}")
                await asyncio.sleep(60)  # Wait a minute before retrying


async def classifier_worker(queue: asyncio.Queue):
    """
    Classifier Worker: Takes posts from queue, classifies them, and updates DB.
    """
    print("Classifier worker started")
    
    while True:
        try:
            # Get item from queue (with timeout to allow periodic checks)
            try:
                item = await asyncio.wait_for(queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            
            # Classify the text
            label = dummy_classify(item["text"])
            
            # Update database
            conn = get_db_connection()
            cur = conn.cursor()
            cur.execute("""
                UPDATE posts
                SET model_class = ?, classified_at = CURRENT_TIMESTAMP
                WHERE channel_id = ? AND telegram_post_id = ?
            """, (label, item["channel_id"], item["telegram_post_id"]))
            conn.commit()
            conn.close()
            
            print(f"Classified {item['link']} as {label}")
            queue.task_done()
            
        except Exception as e:
            print(f"Classifier worker error: {e}")
            await asyncio.sleep(1)


async def main():
    """Main service loop."""
    # Ensure database exists
    if not DB_PATH.exists():
        print("Database not found. Run db_init.py first.")
        return
    
    # Create queue for communication between collector and classifier
    queue = asyncio.Queue(maxsize=1000)
    
    # Run both workers concurrently
    await asyncio.gather(
        collector_worker(queue),
        classifier_worker(queue),
        return_exceptions=True
    )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nService stopped by user")
