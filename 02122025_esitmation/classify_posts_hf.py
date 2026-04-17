import os
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROMPTS_DIR = os.path.join(os.path.dirname(BASE_DIR), "13022026_data_extension")

INPUT_FILE = os.path.join(BASE_DIR, "posts_all.parquet")
OUTPUT_FILE = os.path.join(BASE_DIR, "posts_all_classified_glm-4.7-flash-hf.parquet")
CHECKPOINT_FILE = os.path.join(BASE_DIR, "checkpoint_glm-4.7-flash-hf.parquet")
SYSTEM_PROMPT_FILE = os.path.join(PROMPTS_DIR, "system_prompt.txt")
FEW_SHOTS_FILE = os.path.join(PROMPTS_DIR, "few_shots.txt")

MODEL_ID = "zai-org/glm-4.7-flash"
CONTENT_COLUMN = "html_unwrapped"
CHECKPOINT_INTERVAL = 50
LABEL_COL = "pred_glm-4.7-flash-hf"
BATCH_SIZE = 32  # 4-bit model ~16GB, 8GB headroom for KV cache
HF_TOKEN_ENV_VAR = "HF_TOKEN"


def require_env(name):
    value = os.getenv(name)
    if not value:
        raise RuntimeError(
            f"Environment variable {name} is required before running this script."
        )
    return value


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


def normalize_label(text):
    text = text.strip().lower()
    # strip think tags (some models emit these)
    for tag in ("<think>", "</think>"):
        text = text.replace(tag, "")
    text = text.strip().strip(".,!?;:")
    if text == "tldr":
        return "tldr"
    if text == "other":
        return "other"
    return "invalid"


def classify():
    print("=" * 70)
    print(f"  Model:  {MODEL_ID}")
    print(f"  Input:  {INPUT_FILE}")
    print(f"  Output: {OUTPUT_FILE}")
    print("=" * 70)

    system_prompt, few_shots_raw = load_prompts()
    few_shot_pairs = parse_few_shots(few_shots_raw)
    print(f"System prompt: {len(system_prompt)} chars")
    print(f"Few-shot examples: {len(few_shot_pairs)}")

    hf_token = require_env(HF_TOKEN_ENV_VAR)

    print(f"\nLoading model {MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        token=hf_token,
    )
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        token=hf_token,
        quantization_config=bnb_config,
        device_map="cuda:0",
    )
    model.eval()
    print(f"Model loaded on: {next(model.parameters()).device}")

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

    print(f"\nClassifying from index {start_idx} in batches of {BATCH_SIZE}...\n")
    stats = {"invalid": 0, "invalid_streak": 0}

    indices = list(range(start_idx, len(df)))
    device = next(model.parameters()).device

    for batch_start in tqdm(range(0, len(indices), BATCH_SIZE), desc="Classifying"):
        batch_indices = indices[batch_start : batch_start + BATCH_SIZE]

        # Build prompts for the batch
        batch_texts = []
        for idx in batch_indices:
            post_content = df.iloc[idx][CONTENT_COLUMN]
            if pd.isna(post_content):
                post_content = ""
            post_content = str(post_content)
            messages = build_messages(system_prompt, few_shot_pairs, post_content)
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            batch_texts.append(text)

        # Tokenize with left-padding so all sequences end at the same position
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=False,
        ).to(device)

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=10,
                do_sample=False,
                temperature=1.0,
                pad_token_id=tokenizer.pad_token_id,
            )

        # Decode only the newly generated tokens
        new_tokens = outputs[:, inputs["input_ids"].shape[1]:]
        responses = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

        for idx, raw_response in zip(batch_indices, responses):
            label = normalize_label(raw_response)

            if label == "invalid":
                stats["invalid"] += 1
                stats["invalid_streak"] += 1
                print(f"\n  [!] Invalid at idx {idx} (streak {stats['invalid_streak']}/10): '{raw_response[:60]}'")
                if stats["invalid_streak"] >= 10:
                    done = idx - start_idx + 1
                    print(f"\n{'='*70}")
                    print("STOPPED: 10 consecutive invalid responses.")
                    print(f"{'='*70}")
                    print(f"  Processed: {done},  Invalid: {stats['invalid']}")
                    df.to_parquet(CHECKPOINT_FILE, index=False)
                    print(f"Checkpoint saved: {CHECKPOINT_FILE}")
                    return
            else:
                stats["invalid_streak"] = 0

            df.at[df.index[idx], LABEL_COL] = label
            df.at[df.index[idx], "raw_response"] = raw_response

        global_idx = batch_start + len(batch_indices) + start_idx
        if (global_idx) % CHECKPOINT_INTERVAL < BATCH_SIZE:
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
    print(f"  Invalid: {stats['invalid']}")
    print("=" * 70)


if __name__ == "__main__":
    classify()
