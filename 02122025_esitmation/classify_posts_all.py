import pandas as pd
import requests
import os
import time
from tqdm import tqdm

LMSTUDIO_API_URL = "http://127.0.0.1:1234/v1/chat/completions"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROMPTS_DIR = os.path.join(os.path.dirname(BASE_DIR), "13022026_data_extension")

INPUT_FILE = os.path.join(BASE_DIR, "posts_all.parquet")
OUTPUT_FILE = os.path.join(BASE_DIR, "posts_all_classified_glm-4.7-flash.parquet")
CHECKPOINT_FILE = os.path.join(BASE_DIR, "checkpoint_glm-4.7-flash.parquet")
SYSTEM_PROMPT_FILE = os.path.join(PROMPTS_DIR, "system_prompt.txt")
FEW_SHOTS_FILE = os.path.join(PROMPTS_DIR, "few_shots.txt")

MODEL_NAME = "zai-org/glm-4.7-flash"
CONTENT_COLUMN = "html_unwrapped"
CHECKPOINT_INTERVAL = 50
LABEL_COL = "pred_glm-4.7-flash"


def load_prompts():
    with open(SYSTEM_PROMPT_FILE, "r", encoding="utf-8") as f:
        system_prompt = f.read().strip()
    with open(FEW_SHOTS_FILE, "r", encoding="utf-8") as f:
        few_shots_raw = f.read().strip()
    return system_prompt, few_shots_raw


def parse_few_shots(few_shots_raw):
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
    messages = [{"role": "system", "content": system_prompt}]
    for inp, out in few_shot_pairs:
        messages.append({"role": "user", "content": f"Input:\n{inp}\nOutput:"})
        messages.append({"role": "assistant", "content": out})
    messages.append({"role": "user", "content": f"Input:\n{post_content}\nOutput:"})
    return messages


def call_api(messages, max_retries=3, retry_delay=2):
    payload = {
        "model": MODEL_NAME,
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


def classify():
    print("=" * 70)
    print(f"  Model:  {MODEL_NAME}")
    print(f"  Input:  {INPUT_FILE}")
    print(f"  Output: {OUTPUT_FILE}")
    print("=" * 70)

    system_prompt, few_shots_raw = load_prompts()
    few_shot_pairs = parse_few_shots(few_shots_raw)
    print(f"System prompt: {len(system_prompt)} chars")
    print(f"Few-shot examples: {len(few_shot_pairs)}")

    df = pd.read_parquet(INPUT_FILE)
    print(f"Loaded {len(df)} posts")

    start_idx = 0
    if os.path.exists(CHECKPOINT_FILE):
        checkpoint_df = pd.read_parquet(CHECKPOINT_FILE)
        done = checkpoint_df[LABEL_COL].notna().sum() if LABEL_COL in checkpoint_df.columns else 0
        if done > 0:
            ans = input(f"Found checkpoint with {done}/{len(df)} done. Continue? (y/n): ").strip().lower()
            if ans == "y":
                df = checkpoint_df
                start_idx = done
                print(f"Resuming from index {start_idx}")
            else:
                df[LABEL_COL] = None
                df["raw_response"] = None
    else:
        df[LABEL_COL] = None
        df["raw_response"] = None

    print("\nTesting API connection...")
    test_msgs = [{"role": "user", "content": "Reply with the word hello"}]
    test_resp = call_api(test_msgs)
    if test_resp == "error":
        print("ERROR: Cannot connect to LM Studio. Make sure server is running.")
        return
    if "hello" not in test_resp:
        print(f"WARNING: unexpected test response: '{test_resp}'")
        print("Model may not be working correctly. Aborting.")
        return
    print(f"API ok, test response: '{test_resp}'")

    print(f"\nClassifying from index {start_idx}...\n")
    stats = {"invalid": 0, "invalid_streak": 0}

    for idx in tqdm(range(start_idx, len(df)), desc="Classifying"):
        post_content = df.iloc[idx][CONTENT_COLUMN]
        if pd.isna(post_content):
            post_content = ""
        post_content = str(post_content)

        messages = build_messages(system_prompt, few_shot_pairs, post_content)
        response = call_api(messages)
        label = normalize_label(response)

        if label == "invalid":
            stats["invalid"] += 1
            print(f"\n  [!] Invalid at idx {idx}: '{response[:60]}'")

        df.at[df.index[idx], LABEL_COL] = label
        df.at[df.index[idx], "raw_response"] = response

        if (idx + 1) % CHECKPOINT_INTERVAL == 0:
            df.to_parquet(CHECKPOINT_FILE, index=False)

    df.to_parquet(OUTPUT_FILE, index=False)
    print(f"\nSaved to: {OUTPUT_FILE}")

    if os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)

    done = len(df) - start_idx
    print(f"\n{'='*70}")
    print("RESULTS")
    print(f"{'='*70}")
    dist = df[LABEL_COL].value_counts()
    for lbl, cnt in dist.items():
        print(f"  {lbl}: {cnt} ({cnt / len(df) * 100:.1f}%)")
    print(f"\n  Invalid: {stats['invalid']}")
    print(f"{'='*70}")


if __name__ == "__main__":
    classify()
