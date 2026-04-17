import argparse
import pandas as pd
import requests
import json
import os
import time
from datetime import datetime
from tqdm import tqdm

LMSTUDIO_API_URL = "http://127.0.0.1:1234/v1/chat/completions"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FILE = os.path.join(BASE_DIR, "enriched_data_without_fewshots.parquet")
SYSTEM_PROMPT_FILE = os.path.join(BASE_DIR, "system_prompt.txt")
FEW_SHOTS_FILE = os.path.join(BASE_DIR, "few_shots.txt")

CONTENT_COLUMN = "html_unwrapped"
MAX_POST_CHARS = 12000
CHECKPOINT_INTERVAL = 25


def load_prompts():
    with open(SYSTEM_PROMPT_FILE, "r", encoding="utf-8") as f:
        system_prompt = f.read().strip()
    with open(FEW_SHOTS_FILE, "r", encoding="utf-8") as f:
        few_shots_raw = f.read().strip()
    return system_prompt, few_shots_raw


def parse_few_shots(few_shots_raw):
    """Parse few_shots.txt into list of (input, output) pairs for chat messages."""
    blocks = few_shots_raw.split("Input:\n")
    pairs = []
    for block in blocks:
        block = block.strip()
        if not block or block == "{POST_CONTENT}\nOutput:":
            continue
        if "\nOutput:\n" in block:
            inp, out = block.split("\nOutput:\n", 1)
            out = out.strip()
            if out and inp.strip():
                pairs.append((inp.strip(), out.strip()))
    return pairs


def build_messages(system_prompt, few_shot_pairs, post_content):
    """Build the chat messages list: system + few-shot examples + actual query."""
    messages = [{"role": "system", "content": system_prompt}]

    for inp, out in few_shot_pairs:
        messages.append({"role": "user", "content": f"Input:\n{inp}\nOutput:"})
        messages.append({"role": "assistant", "content": out})

    messages.append({"role": "user", "content": f"Input:\n{post_content}\nOutput:"})
    return messages


def call_api(messages, model_name, max_retries=3, retry_delay=2):
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "repeat_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "seed": 42,
        "max_tokens": 10,
        "min_p": 0,
        "stream": False,
    }


    for attempt in range(max_retries):
        try:
            response = requests.post(LMSTUDIO_API_URL, json=payload, timeout=60)

            if response.status_code == 200:
                result = response.json()
                text = result["choices"][0]["message"]["content"].strip().lower()
                # Strip thinking tags if present
                text = text.replace("<think>", "").replace("</think>", "").strip()
                if text:
                    return text.strip(".,!?;:")
                return "error"
            elif response.status_code == 400 and "context" in response.text.lower():
                return "CONTEXT_OVERFLOW"
            else:
                print(f"  API Error (attempt {attempt + 1}/{max_retries}): {response.status_code}")
        except requests.exceptions.RequestException as e:
            print(f"  Request failed (attempt {attempt + 1}/{max_retries}): {e}")

        if attempt < max_retries - 1:
            time.sleep(retry_delay)

    return "error"


def normalize_label(response):
    if response == "tldr":
        return "tldr"
    if response == "other":
        return "other"
    return "invalid"


def make_output_path(model_name):
    """Create output filename from model name, e.g. qwen/qwen3-30b -> qwen3-30b."""
    safe_name = model_name.replace("/", "_").replace("\\", "_").replace(":", "_")
    return os.path.join(BASE_DIR, f"classified_{safe_name}.parquet")


def make_checkpoint_path(model_name):
    safe_name = model_name.replace("/", "_").replace("\\", "_").replace(":", "_")
    return os.path.join(BASE_DIR, f"checkpoint_{safe_name}.parquet")


def classify(model_name):
    print("=" * 70)
    print(f"  Model:  {model_name}")
    print(f"  Input:  {INPUT_FILE}")
    output_path = make_output_path(model_name)
    print(f"  Output: {output_path}")
    print("=" * 70)

    # Load prompts
    system_prompt, few_shots_raw = load_prompts()
    few_shot_pairs = parse_few_shots(few_shots_raw)
    print(f"System prompt: {len(system_prompt)} chars")
    print(f"Few-shot examples: {len(few_shot_pairs)}")

    # Load data
    df = pd.read_parquet(INPUT_FILE)
    print(f"Loaded {len(df)} posts")

    # Check checkpoint
    checkpoint_path = make_checkpoint_path(model_name)
    label_col = f"pred_{model_name.split('/')[-1]}"
    start_idx = 0

    if os.path.exists(checkpoint_path):
        checkpoint_df = pd.read_parquet(checkpoint_path)
        done = checkpoint_df[label_col].notna().sum() if label_col in checkpoint_df.columns else 0
        if done > 0:
            ans = input(f"Found checkpoint with {done}/{len(df)} done. Continue? (y/n): ").strip().lower()
            if ans == "y":
                df = checkpoint_df
                start_idx = done
                print(f"Resuming from index {start_idx}")
            else:
                df[label_col] = None
                df["raw_response"] = None
    else:
        df[label_col] = None
        df["raw_response"] = None

    # Test API
    print("\nTesting API connection...")
    test_msgs = [{"role": "user", "content": "Reply with the word hello"}]
    test_resp = call_api(test_msgs, model_name)
    if test_resp == "error":
        print("ERROR: Cannot connect to LM Studio. Make sure server is running.")
        return
    print(f"API ok, test response: '{test_resp}'")

    # Classify
    print(f"\nClassifying from index {start_idx}...\n")
    stats = {"truncated": 0, "invalid": 0, "invalid_streak": 0}

    for idx in tqdm(range(start_idx, len(df)), desc="Classifying"):
        post_content = df.iloc[idx][CONTENT_COLUMN]
        if pd.isna(post_content):
            post_content = ""
        post_content = str(post_content)

        if len(post_content) > MAX_POST_CHARS:
            post_content = post_content[:MAX_POST_CHARS] + "... [TRUNCATED]"
            stats["truncated"] += 1

        messages = build_messages(system_prompt, few_shot_pairs, post_content)
        response = call_api(messages, model_name)
        label = normalize_label(response)

        if label == "invalid":
            stats["invalid"] += 1
            stats["invalid_streak"] += 1
            print(f"\n  [!] Invalid response at idx {idx} (streak {stats['invalid_streak']}/10): '{response[:60]}'")
            if stats["invalid_streak"] >= 10:
                done = idx - start_idx + 1
                valid = done - stats["invalid"]
                print(f"\n{'='*70}")
                print(f"STOPPED: 10 consecutive invalid responses — model is producing gibberish.")
                print(f"{'='*70}")
                print(f"  Processed:  {done}")
                print(f"  Valid:      {valid}")
                print(f"  Invalid:    {stats['invalid']}")
                print(f"  Truncated:  {stats['truncated']}")
                print(f"\nRestart LM Studio, reload the model, then re-run this script.")
                print(f"It will resume from the last valid checkpoint automatically.")
                df.to_parquet(checkpoint_path, index=False)
                print(f"Checkpoint saved: {checkpoint_path}")
                return
        else:
            stats["invalid_streak"] = 0

        df.at[df.index[idx], label_col] = label
        df.at[df.index[idx], "raw_response"] = response

        if (idx + 1) % CHECKPOINT_INTERVAL == 0:
            df.to_parquet(checkpoint_path, index=False)

    # Save final
    df.to_parquet(output_path, index=False)
    print(f"\nSaved to: {output_path}")

    # Cleanup checkpoint
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    # Summary
    print(f"\n{'='*70}")
    print("RESULTS")
    print(f"{'='*70}")
    dist = df[label_col].value_counts()
    for lbl, cnt in dist.items():
        print(f"  {lbl}: {cnt} ({cnt / len(df) * 100:.1f}%)")
    print(f"\n  Invalid: {stats['invalid']}, Truncated: {stats['truncated']}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify posts using LM Studio with a given model")
    parser.add_argument("model", help="Model name, e.g. qwen/qwen3-next-80b")
    args = parser.parse_args()
    classify(args.model)
