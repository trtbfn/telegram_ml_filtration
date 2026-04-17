# -*- coding: utf-8 -*-
"""
Telegram bot for ML Feed system.

Handles:
- User subscriptions (/start)
- Sending TLDR digests (/digest)
- Collecting feedback via inline buttons
- Channel suggestions (/addchannel @name)

Usage:
    python bot.py

Requires BOT_TOKEN environment variable or config file.
"""
import os
import sqlite3
from pathlib import Path
from typing import Optional

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CommandHandler,
    CallbackQueryHandler,
    ContextTypes,
)

DB_PATH = Path("ml_feed.db")
DIGEST_SIZE = 10  # Number of posts to send in digest


def get_db_connection():
    """Get a database connection."""
    return sqlite3.connect(DB_PATH, timeout=5.0)


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /start command - subscribe user."""
    chat_id = update.effective_chat.id
    
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("INSERT OR IGNORE INTO subscribers(chat_id) VALUES (?);", (chat_id,))
    conn.commit()
    conn.close()
    
    await update.message.reply_text(
        "👋 Welcome to ML Telegram Feed!\n\n"
        "I'll send you links to ML-relevant posts from curated channels.\n\n"
        "Commands:\n"
        "/digest - Get recent TLDR posts\n"
        "/addchannel @name - Suggest a new channel to monitor"
    )


async def digest_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /digest command - send recent TLDR posts."""
    chat_id = update.effective_chat.id
    
    # Check if user is subscribed
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT chat_id FROM subscribers WHERE chat_id = ?;", (chat_id,))
    if not cur.fetchone():
        conn.close()
        await update.message.reply_text(
            "Please use /start first to subscribe."
        )
        return
    
    # Get recent TLDR posts
    cur.execute("""
        SELECT id, link
        FROM posts
        WHERE model_class = 'tldr'
        ORDER BY classified_at DESC
        LIMIT ?;
    """, (DIGEST_SIZE,))
    posts = cur.fetchall()
    conn.close()
    
    if not posts:
        await update.message.reply_text("No TLDR posts available yet.")
        return
    
    # Send each post with feedback buttons
    for post_id, link in posts:
        keyboard = [
            [
                InlineKeyboardButton("✅ TLDR", callback_data=f"fb:{post_id}:tldr"),
                InlineKeyboardButton("❌ Not TLDR", callback_data=f"fb:{post_id}:other"),
            ]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        await update.message.reply_text(
            link,
            reply_markup=reply_markup
        )


async def addchannel_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /addchannel command - add a new channel."""
    chat_id = update.effective_chat.id
    
    # Check if user is subscribed
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT chat_id FROM subscribers WHERE chat_id = ?;", (chat_id,))
    if not cur.fetchone():
        conn.close()
        await update.message.reply_text("Please use /start first to subscribe.")
        return
    
    # Parse channel name from command
    if not context.args:
        await update.message.reply_text(
            "Usage: /addchannel @channelname\n"
            "Example: /addchannel @somechannel"
        )
        return
    
    channel_name = context.args[0].strip()
    if not channel_name.startswith("@"):
        channel_name = f"@{channel_name}"
    
    # TODO: Verify channel exists using Telegram Bot API
    # For now, we'll just check if it's a valid format
    if len(channel_name) < 2:
        await update.message.reply_text("❌ Invalid channel name format.")
        return
    
    # Try to verify channel exists (simplified - in production use getChat API)
    # For now, we'll add it if format is valid
    try:
        # In production, use bot.get_chat() to verify
        # For now, we'll just add it
        cur.execute("INSERT OR IGNORE INTO channels(name) VALUES (?);", (channel_name,))
        if cur.rowcount > 0:
            conn.commit()
            await update.message.reply_text(
                f"✅ Channel {channel_name} added!\n\n"
                "Note: Channel will be verified on next collector run."
            )
        else:
            await update.message.reply_text(f"Channel {channel_name} already exists.")
        conn.close()
    except sqlite3.Error as e:
        conn.close()
        await update.message.reply_text(f"❌ Error adding channel: {e}")


async def feedback_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle feedback from inline buttons."""
    query = update.callback_query
    await query.answer()
    
    # Parse callback data: fb:post_id:label
    data = query.data
    if not data.startswith("fb:"):
        return
    
    parts = data.split(":")
    if len(parts) != 3:
        return
    
    _, post_id_str, label = parts
    
    if label not in ["tldr", "other"]:
        return
    
    try:
        post_id = int(post_id_str)
        chat_id = query.from_user.id
        
        # Store feedback
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("""
            INSERT OR REPLACE INTO feedback(chat_id, post_id, label, created_at)
            VALUES (?, ?, ?, CURRENT_TIMESTAMP);
        """, (chat_id, post_id, label))
        conn.commit()
        conn.close()
        
        # Update message to remove buttons
        await query.edit_message_reply_markup(reply_markup=None)
        await query.message.reply_text(f"Thanks! Marked as {label}.")
        
    except (ValueError, sqlite3.Error) as e:
        print(f"Error processing feedback: {e}")


def main():
    """Start the bot."""
    # Get bot token from environment or config
    bot_token = os.getenv("BOT_TOKEN")
    if not bot_token:
        # Try to read from config file
        config_path = Path("bot_config.txt")
        if config_path.exists():
            bot_token = config_path.read_text().strip()
        else:
            print("Error: BOT_TOKEN environment variable not set and bot_config.txt not found.")
            print("Please set BOT_TOKEN or create bot_config.txt with your bot token.")
            return
    
    # Create application
    application = Application.builder().token(bot_token).build()
    
    # Register handlers
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("digest", digest_command))
    application.add_handler(CommandHandler("addchannel", addchannel_command))
    application.add_handler(CallbackQueryHandler(feedback_callback, pattern="^fb:"))
    
    # Check database exists
    if not DB_PATH.exists():
        print("Error: Database not found. Run db_init.py first.")
        return
    
    print("Bot started. Press Ctrl+C to stop.")
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
