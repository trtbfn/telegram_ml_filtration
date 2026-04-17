# telegram_ml_filtration

Standalone scripts and experiments extracted from `telegram_ml_tldr/release/code`.

## Local setup

- `HF_TOKEN` is required for `02122025_esitmation/classify_posts_hf.py`.
- `BOT_TOKEN` can be provided as an environment variable for `mldigest/bot.py`.
- For local bot-only development, copy `mldigest/bot_config.example.txt` to `mldigest/bot_config.txt` and replace the placeholder token. The real `bot_config.txt` is gitignored.

## PowerShell example

```powershell
$env:HF_TOKEN = "your_huggingface_token"
$env:BOT_TOKEN = "your_telegram_bot_token"
```
