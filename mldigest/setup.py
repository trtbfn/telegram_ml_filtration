# -*- coding: utf-8 -*-
"""
Setup script: Initialize database and load channels.

Usage:
    python setup.py

This will:
1. Initialize the database (db_init.py)
2. Load channels from scrape_tme_parquet.py (channel_registry.py)
"""
from db_init import init_database
from channel_registry import sync_channels


def main():
    print("Setting up ML Telegram Feed system...")
    print("=" * 50)
    
    print("\n1. Initializing database...")
    init_database()
    
    print("\n2. Loading channels...")
    sync_channels()
    
    print("\n" + "=" * 50)
    print("Setup complete!")
    print("\nNext steps:")
    print("1. Set BOT_TOKEN environment variable or create bot_config.txt")
    print("2. Run 'python service.py' to start the collector/classifier")
    print("3. Run 'python bot.py' to start the Telegram bot")


if __name__ == "__main__":
    main()
