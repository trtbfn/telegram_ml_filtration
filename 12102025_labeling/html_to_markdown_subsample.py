# -*- coding: utf-8 -*-
"""HTML to Markdown Conversion using jinaai/ReaderLM-v2

Converts content_html column to markdown format.
"""

import torch
import pandas as pd
import json
from pathlib import Path
from typing import List, Optional, Tuple
from dataclasses import dataclass
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")


# ============================================
# Configuration
# ============================================

@dataclass
class Config:
    model_name: str = "jinaai/ReaderLM-v2"
    input_parquet: str = "02122025_esitmation/test_tldr.parquet"
    output_parquet: str = "02122025_esitmation/test_markdown_subsample.parquet"
    html_column: str = "content_html"
    markdown_column: str = "markdown"
    max_input_length: int = 16000  # Max input tokens
    max_new_tokens: int = 4096  # Max output tokens
    subsample_size: int = 20  # Only process this many examples
    
    # Cache paths
    cache_dir: str = "12102025_labeling/cache"
    cache_file: str = "markdown_cache_subsample.json"
    
    def __post_init__(self):
        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
        self.cache_path = str(Path(self.cache_dir) / self.cache_file)


# ============================================
# Caching
# ============================================

def load_cache(config: Config) -> Tuple[dict, int]:
    """Load cached markdown conversions."""
    cache_path = Path(config.cache_path)
    if cache_path.exists():
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            cache = data.get('conversions', {})
            last_idx = data.get('last_idx', -1)
            print(f"Loaded {len(cache)} cached conversions (last idx: {last_idx})")
            return cache, last_idx
        except Exception as e:
            print(f"Error loading cache: {e}")
    return {}, -1


def save_cache(cache: dict, last_idx: int, config: Config):
    """Save cache to disk."""
    data = {
        'conversions': cache,
        'last_idx': last_idx
    }
    with open(config.cache_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False)


# ============================================
# Model Loading
# ============================================

def load_model_and_tokenizer(config: Config):
    """Load ReaderLM-v2 model and tokenizer."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    
    print(f"Loading model: {config.model_name}")
    
    # Device + dtype selection
    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.bfloat16
    else:
        device = "cpu"
        dtype = torch.float32
    
    print(f"Using device: {device}, dtype: {dtype}")
    
    tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model.eval()
    print(f"Model loaded")
    
    return model, tokenizer


# ============================================
# HTML to Markdown Conversion
# ============================================

def html_to_markdown(
    html_content: str,
    model,
    tokenizer,
    config: Config,
) -> str:
    """Convert HTML to markdown using ReaderLM-v2."""
    
    if not html_content or not html_content.strip():
        return ""
    
    # Clean up HTML - remove excessive whitespace
    html_content = ' '.join(html_content.split())
    
    # Truncate if too long
    if len(html_content) > config.max_input_length * 4:  # Rough char estimate
        html_content = html_content[:config.max_input_length * 4]
    
    # Build the prompt - ReaderLM expects HTML in code block
    messages = [
        {
            "role": "user",
            "content": f"Convert the following HTML to clean Markdown:\n```html\n{html_content}\n```"
        }
    ]
    
    # Apply chat template if available
    if hasattr(tokenizer, 'apply_chat_template'):
        prompt = tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
    else:
        prompt = f"Convert the following HTML to clean Markdown:\n```html\n{html_content}\n```\n\nMarkdown:"
    
    # Tokenize
    inputs = tokenizer(
        prompt, 
        return_tensors="pt", 
        truncation=True, 
        max_length=config.max_input_length
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    prompt_length = inputs["input_ids"].shape[1]
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=config.max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.08,
        )
    
    # Decode - only the generated part
    generated_ids = outputs[0, prompt_length:]
    markdown = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    
    # Clean up - remove any code block markers if present
    if markdown.startswith("```markdown"):
        markdown = markdown[len("```markdown"):].strip()
    if markdown.startswith("```"):
        markdown = markdown[3:].strip()
    if markdown.endswith("```"):
        markdown = markdown[:-3].strip()
    
    return markdown


# ============================================
# Batch Processing
# ============================================

def process_html_to_markdown(
    html_contents: List[str],
    model,
    tokenizer,
    config: Config,
) -> List[str]:
    """Process all HTML contents to markdown with caching."""
    
    # Load cache
    cache, last_idx = load_cache(config)
    
    # Check if cache is complete
    if len(cache) == len(html_contents):
        print("Using complete cache")
        return [cache.get(str(i), "") for i in range(len(html_contents))]
    
    # Process with caching
    results = []
    save_every = 50
    
    print(f"Processing {len(html_contents)} HTML contents...")
    
    for i, html in enumerate(tqdm(html_contents, desc="Converting HTML to Markdown")):
        # Check cache first
        cache_key = str(i)
        if cache_key in cache:
            results.append(cache[cache_key])
            continue
        
        try:
            markdown = html_to_markdown(html, model, tokenizer, config)
            results.append(markdown)
            cache[cache_key] = markdown
        except Exception as e:
            print(f"\nError processing index {i}: {e}")
            results.append("")
            cache[cache_key] = ""
        
        # Periodic save
        if (i + 1) % save_every == 0:
            save_cache(cache, i, config)
            print(f"\nSaved cache at index {i}")
    
    # Final save
    save_cache(cache, len(html_contents) - 1, config)
    
    return results


# ============================================
# Main
# ============================================

def main():
    config = Config()
    
    # Load data
    print(f"Loading data from: {config.input_parquet}")
    df_full = pd.read_parquet(config.input_parquet)
    print(f"Loaded {len(df_full)} rows total")
    
    # Take subsample
    df = df_full.head(config.subsample_size).copy()
    print(f"Using subsample of {len(df)} rows")
    print(f"Columns: {df.columns.tolist()}")
    
    # Get HTML contents
    html_contents = df[config.html_column].fillna("").tolist()
    
    # Load model
    model, tokenizer = load_model_and_tokenizer(config)
    
    # Convert to markdown
    markdown_contents = process_html_to_markdown(
        html_contents, model, tokenizer, config
    )
    
    # Free GPU memory
    del model
    torch.cuda.empty_cache()
    
    # Add markdown column
    df[config.markdown_column] = markdown_contents
    
    # Save results
    df.to_parquet(config.output_parquet, index=False)
    print(f"\nSaved to: {config.output_parquet}")
    
    # Also save CSV for easy viewing
    csv_path = config.output_parquet.replace(".parquet", ".csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved CSV to: {csv_path}")
    
    # Print samples
    print("\n" + "=" * 80)
    print("SAMPLE CONVERSIONS")
    print("=" * 80)
    
    for i in range(min(3, len(df))):
        print(f"\n--- Sample {i+1} ---")
        html_preview = html_contents[i][:200] + "..." if len(html_contents[i]) > 200 else html_contents[i]
        md_preview = markdown_contents[i][:200] + "..." if len(markdown_contents[i]) > 200 else markdown_contents[i]
        print(f"HTML: {html_preview}")
        print(f"Markdown: {md_preview}")
    
    return df


if __name__ == "__main__":
    main()

