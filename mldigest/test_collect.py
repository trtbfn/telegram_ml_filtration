# -*- coding: utf-8 -*-
"""
Test collection script: Collect posts from last 24 hours once and exit.

Usage:
    python test_collect.py

This script:
1. Collects posts from all channels
2. Filters posts from the last 24 hours
3. Classifies them
4. Exits (doesn't run continuously)
"""
import asyncio
import random
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

import httpx
from selectolax.parser import HTMLParser

DB_PATH = Path("ml_feed.db")


def get_db_connection():
    """Get a database connection."""
    return sqlite3.connect(DB_PATH, timeout=5.0)


def dummy_classify(text: str) -> str:
    """
    Dummy classifier that randomly assigns 'tldr' or 'other'.
    """
    return random.choice(["tldr", "other"])


def parse_post_id_from_url(url: str) -> Optional[int]:
    """Extract post ID from Telegram URL."""
    parts = url.rstrip("/").split("/")
    if len(parts) >= 2:
        try:
            return int(parts[-1])
        except ValueError:
            return None
    return None


def parse_datetime_from_html(wrap_node) -> Optional[datetime]:
    """Extract datetime from Telegram post HTML."""
    time_elem = wrap_node.css_first(".tgme_widget_message_date time")
    if time_elem:
        dt_str = time_elem.attributes.get("datetime")
        if dt_str:
            try:
                # Parse ISO format datetime: "2024-12-08T10:30:00+00:00"
                dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
                return dt
            except (ValueError, AttributeError):
                pass
    return None


async def fetch_channel_page(client: httpx.AsyncClient, channel_name: str, 
                             before: Optional[int] = None) -> Optional[str]:
    """Fetch a page from a Telegram channel."""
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


def extract_posts_from_html(html: str, channel_name: str, 
                            cutoff_time: datetime) -> tuple[List[Dict], Optional[int], bool]:
    """
    Extract post information from HTML.
    Returns: (posts_list, min_post_id, should_continue_pagination)
    should_continue_pagination is True if we found posts older than 24 hours
    """
    doc = HTMLParser(html)
    posts = []
    min_id = None
    found_old_post = False
    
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
            link_elem = wrap.css_first(".tgme_widget_message_date a")
            if link_elem and link_elem.attributes.get("href"):
                href = link_elem.attributes["href"]
                post_id = parse_post_id_from_url(href)
        
        if not post_id or post_id < 2:
            continue
        
        # Extract datetime
        post_dt = parse_datetime_from_html(wrap)
        
        # If post is older than cutoff_time, mark that we found old posts
        if post_dt and post_dt < cutoff_time:
            found_old_post = True
        
        # Only include posts from last 24 hours
        if post_dt and post_dt >= cutoff_time:
            # Extract text content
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
                "datetime": post_dt,
            })
        
        if min_id is None or (post_id and post_id < min_id):
            min_id = post_id
    
    return posts, min_id, found_old_post


async def collect_channel_posts(client: httpx.AsyncClient, channel_name: str, 
                                cutoff_time: datetime) -> List[Dict]:
    """Collect all posts from a channel from the last 24 hours."""
    all_posts = []
    before = None
    max_pages = 10  # Limit pagination to avoid infinite loops
    
    for page in range(max_pages):
        html = await fetch_channel_page(client, channel_name, before)
        if not html:
            break
        
        posts, min_id, found_old_post = extract_posts_from_html(html, channel_name, cutoff_time)
        all_posts.extend(posts)
        
        print(f"  Page {page + 1}: Found {len(posts)} posts from last 24h (total: {len(all_posts)})")
        
        # If we found old posts or no more posts, stop paginating
        if not found_old_post or not min_id or min_id == before:
            break
        
        before = min_id - 1
        await asyncio.sleep(0.5)  # Small delay between pages
    
    return all_posts


async def main():
    """Main test collection function."""
    if not DB_PATH.exists():
        print("Database not found. Run db_init.py first.")
        return
    
    # Calculate cutoff time (24 hours ago)
    cutoff_time = datetime.now(timezone.utc) - timedelta(hours=24)
    print(f"Collecting posts from last 24 hours (since {cutoff_time.isoformat()})")
    print("=" * 70)
    
    # Get all channels
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, name FROM channels;")
    channels = cur.fetchall()
    conn.close()
    
    if not channels:
        print("No channels found in database. Run channel_registry.py first.")
        return
    
    print(f"Found {len(channels)} channels to process\n")
    
    total_new_posts = 0
    total_classified = 0
    
    async with httpx.AsyncClient(http2=True, timeout=12.0) as client:
        conn = get_db_connection()
        cur = conn.cursor()
        
        for channel_id, channel_name in channels:
            print(f"Processing channel: {channel_name}")
            try:
                # Collect posts from last 24 hours
                posts = await collect_channel_posts(client, channel_name, cutoff_time)
                
                for post in posts:
                    # Insert or ignore if already exists
                    cur.execute("""
                        INSERT OR IGNORE INTO posts(channel_id, telegram_post_id, link)
                        VALUES (?, ?, ?);
                    """, (channel_id, post["telegram_post_id"], post["link"]))
                    
                    if cur.rowcount > 0:
                        total_new_posts += 1
                        # Classify immediately
                        label = dummy_classify(post["text"])
                        cur.execute("""
                            UPDATE posts
                            SET model_class = ?, classified_at = CURRENT_TIMESTAMP
                            WHERE channel_id = ? AND telegram_post_id = ?
                        """, (label, channel_id, post["telegram_post_id"]))
                        total_classified += 1
                        print(f"  ✓ {post['link']} -> {label}")
                
                conn.commit()
                await asyncio.sleep(1)  # Delay between channels
                
            except Exception as e:
                print(f"  ✗ Error processing {channel_name}: {e}")
                conn.rollback()
        
        conn.close()
    
    print("\n" + "=" * 70)
    print(f"Collection complete!")
    print(f"  New posts collected: {total_new_posts}")
    print(f"  Posts classified: {total_classified}")
    print(f"\nYou can now test the bot with /digest command")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nCollection stopped by user")












