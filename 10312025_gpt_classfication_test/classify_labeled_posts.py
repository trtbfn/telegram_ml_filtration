import pandas as pd
import requests
import json
from tqdm import tqdm
import time
from datetime import datetime

# Configuration
LMSTUDIO_API_URL = "http://127.0.0.1:1234/v1/chat/completions"
# Model seed in LM Studio 42
MODEL_NAME = "qwen/qwen3-30b-a3b-2507"
INPUT_FILE = r"F:\repos\telegram_ml_tldr\10312025_gpt_classfication_test\labeled_posts_corrected.csv"
OUTPUT_FILE = r"F:\repos\telegram_ml_tldr\10312025_gpt_classfication_test\labeled_posts_with_predictions.csv"
OUTPUT_PARQUET = r"F:\repos\telegram_ml_tldr\10312025_gpt_classfication_test\labeled_posts_with_predictions.parquet"

# Prompt template
PROMPT_TEMPLATE = """You are an expert text classifier. Your task is to label the following post as either tldr (technical content) or other (non-technical/personal content).

Instructions:

Analyze the raw HTML content. The presence and attributes of tags (e.g., <a href="...">, <code>, <pre>) are important signals.

Follow the decision rubric to determine the correct label.

Your output must be a single word: tldr or other.

Do not provide any explanation, confidence score, or any other text.

--- DECISION RUBRIC ---

Label tldr if the post contains ANY of the following:
1. Explanations of algorithms, models, architectures, or technical concepts with specific names/details
2. Descriptions of how technical systems/methods work, including training procedures, architectures, or implementations
3. Technical announcements with details about what was released/improved
4. Discussions of research papers, models, or tools WITH explanation of what they do
5. Code examples, mathematical notation, technical formulas, or architecture descriptions
6. Technical comparisons, benchmark results, or performance metrics

IMPORTANT: 
- A post can be "tldr" even if it contains links! Focus on the technical content IN THE POST.
- Even SHORT posts can be "tldr" if they contain technical details (model names, methodologies, specific technical concepts)
- Look for technical keywords: model names (GPT, BERT, etc.), ML concepts (training, fine-tuning, etc.), technical terms

Label other for ALL of these cases:
1. PURE LINK DROPS: Posts with ONLY a link and a title/brief description, with NO technical explanation
   Examples: "Great paper: [link]", "Check this out: [link]", "[link only]", "Interesting: [link]"
2. Personal updates, opinions, rants, jokes, memes, entertainment, casual conversation
3. Event announcements, livestream notifications, administrative messages
4. Job postings, recruiting content, career advice
5. Very short posts without technical content (<200 chars with no technical details)

Decision Process:

1. Does the post mention specific technical concepts, models, algorithms, or methods BY NAME? → Likely tldr
2. Does the post explain HOW something works technically (even briefly)? → Likely tldr
3. Does it contain technical details like training procedures, architectures, metrics? → Likely tldr
4. Is it ONLY a link with generic praise/intro and no technical details? → other
5. Is it personal, entertainment, or administrative content? → other

--- EXAMPLES ---

Example 1 - other (pure link drop):
"it's one of most important paper in RL: https://arxiv.org/paper.pdf"
Reason: Only brief description, no explanation of what the paper contains

Example 2 - tldr (short but technical):
"ChatGPT scored 60% on USMLE medical test, passing threshold, surpassing previous BioGPT model"
Reason: Mentions specific models (ChatGPT, BioGPT), benchmark (USMLE), and results (60%)

Example 3 - tldr (has link with technical details):
"Microsoft released TORA LLMs based on LLaMA 2 7B-70B for math problems. Training: generated GPT-4 trajectories, fine-tuned LLaMA, then generated new trajectories and corrected with teacher models. https://arxiv.org/paper.pdf"
Reason: Specific models, training methodology explained

Example 4 - tldr (detailed explanation):
"DQN combines Q-learning with deep neural networks. Key innovation: experience replay breaks correlation between samples, separate target network stabilizes training. Learns Atari from pixels."
Reason: Algorithm explanation with specific technical details

Example 5 - other (pure link drop):
"Free Online book about RL algorithms: https://site.com/book"
Reason: Just resource promotion, no technical content

Example 6 - tldr (short but has technical content):
"GPT-4 Omni demo shows new computer vision capabilities. Greg Brockman's 5-min video."
Reason: Mentions specific model (GPT-4 Omni) and capability (computer vision)

Example 7 - other (non-technical):
"Тяжёлая неделя была, давайте что ли мемотред!"
Reason: Personal update, no technical content

--- POST FOR CLASSIFICATION ---

{POST_CONTENT}"""


def call_lmstudio_api(prompt, max_retries=3, retry_delay=2):
    """Call LM Studio API with retry logic"""
    
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": "You are a classifier. Respond with ONLY one word: either 'tldr' or 'other'."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.0,  # Zero temperature for maximum consistency
        "max_tokens": 10,    # Enough for thinking + answer (we'll strip <think> tags in post-processing)
        "stream": False
    }
    
    for attempt in range(max_retries):
        try:
            response = requests.post(
                LMSTUDIO_API_URL,
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                assistant_message = result['choices'][0]['message']['content'].strip().lower()
                
                # Remove any thinking tags if they slipped through
                assistant_message = assistant_message.replace('<think>', '').replace('</think>', '').strip()
                
                # Extract just the first word
                if assistant_message:
                    # Split and get first word, remove any punctuation
                    first_word = assistant_message.split()[0] if assistant_message.split() else "error"
                    first_word = first_word.strip('.,!?;:')
                    return first_word
                else:
                    return "error"
            elif response.status_code == 400 and "context" in response.text.lower():
                # Context overflow - return special marker
                return "CONTEXT_OVERFLOW"
            else:
                print(f"API Error (attempt {attempt + 1}/{max_retries}): {response.status_code} - {response.text}")
                
        except requests.exceptions.RequestException as e:
            print(f"Request failed (attempt {attempt + 1}/{max_retries}): {str(e)}")
        
        if attempt < max_retries - 1:
            time.sleep(retry_delay)
    
    return "error"


def classify_posts():
    """Main function to classify all posts"""
    
    print("="*80)
    print("POST CLASSIFICATION WITH LM STUDIO")
    print("Comparing Model Predictions vs Manual Labels")
    print("="*80)
    print(f"Model: {MODEL_NAME}")
    print(f"API: {LMSTUDIO_API_URL}")
    print(f"Input: {INPUT_FILE}")
    print(f"Output: {OUTPUT_FILE}")
    print("="*80)
    
    # Load data
    print("\n[1/4] Loading data...")
    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df)} posts with manual labels")
    
    # Show distribution of existing labels
    print("\nExisting Label Distribution:")
    label_dist = df['label'].value_counts()
    for label, count in label_dist.items():
        percentage = (count / len(df)) * 100
        print(f"  {label}: {count:,} ({percentage:.2f}%)")
    
    # Check if we have previous progress
    checkpoint_file = "classification_checkpoint_labeled.csv"
    start_idx = 0
    
    try:
        checkpoint_df = pd.read_csv(checkpoint_file)
        if len(checkpoint_df) > 0 and 'predicted_label' in checkpoint_df.columns:
            print(f"\n[CHECKPOINT] Found previous progress: {checkpoint_df['predicted_label'].notna().sum()} posts already classified")
            user_input = input("Continue from checkpoint? (y/n): ").strip().lower()
            if user_input == 'y':
                df = checkpoint_df
                start_idx = df['predicted_label'].notna().sum()
                print(f"Resuming from post {start_idx}")
    except:
        # Initialize columns if starting fresh
        df['predicted_label'] = None
        df['raw_response'] = None
        df['classification_timestamp'] = None
        df['was_truncated'] = False
    
    # Test API connection
    print("\n[2/4] Testing API connection...")
    test_prompt = "Reply with just the word 'hello'"
    test_response = call_lmstudio_api(test_prompt)
    
    if test_response == "error":
        print("ERROR: Cannot connect to LM Studio API. Please ensure:")
        print("  1. LM Studio is running")
        print("  2. The model is loaded")
        print("  3. The local server is started")
        print("  4. The API is accessible at http://127.0.0.1:1234")
        return
    
    print(f"API test successful! Response: '{test_response}'")
    
    # Classify posts
    print(f"\n[3/4] Classifying posts (starting from index {start_idx})...")
    print("This may take a while. Progress will be saved periodically.\n")
    
    checkpoint_interval = 10  # Save every 10 posts
    total_posts = len(df)
    
    # Track statistics
    context_overflow_count = 0
    truncated_count = 0
    
    for idx in tqdm(range(start_idx, total_posts), desc="Classifying"):
        # Get post content
        post_content = df.iloc[idx]['html_unwrapped']
        
        # Handle NaN/None
        if pd.isna(post_content):
            post_content = ""
        
        post_content = str(post_content)
        
        # Truncate if too long (rough estimate: 4096 tokens = ~16000 chars, leaving room for prompt)
        # Our base prompt is ~1616 chars, so we have ~14400 chars for content
        MAX_POST_CHARS = 12000  # Conservative limit to stay under 4096 tokens
        was_truncated = False
        if len(post_content) > MAX_POST_CHARS:
            post_content = post_content[:MAX_POST_CHARS] + "... [TRUNCATED]"
            was_truncated = True
            truncated_count += 1
        
        # Create prompt
        prompt = PROMPT_TEMPLATE.replace("{POST_CONTENT}", post_content)
        
        # Call API
        response = call_lmstudio_api(prompt)
        
        # Handle context overflow (shouldn't happen now with truncation, but just in case)
        if response == "CONTEXT_OVERFLOW":
            context_overflow_count += 1
            label = 'error_context_overflow'
        # Extract label (should be 'tldr' or 'other')
        elif response == 'tldr':
            label = 'tldr'
        elif response == 'other':
            label = 'other'
        elif 'tldr' in response:
            label = 'tldr'
        elif 'other' in response:
            label = 'other'
        else:
            label = 'unknown'
        
        # Save to dataframe
        df.at[df.index[idx], 'predicted_label'] = label
        df.at[df.index[idx], 'raw_response'] = response
        df.at[df.index[idx], 'classification_timestamp'] = datetime.now().isoformat()
        df.at[df.index[idx], 'was_truncated'] = was_truncated
        
        # Save checkpoint periodically
        if (idx + 1) % checkpoint_interval == 0:
            df.to_csv(checkpoint_file, index=False)
    
    # Calculate agreement/accuracy
    df['match'] = df['label'] == df['predicted_label']
    
    # Final save
    print("\n[4/4] Saving results...")
    print(f"\nProcessing Statistics:")
    print(f"  Posts truncated: {truncated_count} ({truncated_count/total_posts*100:.2f}%)")
    print(f"  Context overflows: {context_overflow_count}")
    
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved CSV to: {OUTPUT_FILE}")
    
    # Also save as parquet
    df.to_parquet(OUTPUT_PARQUET, index=False)
    print(f"Saved Parquet to: {OUTPUT_PARQUET}")
    
    # Clean up checkpoint
    import os
    if os.path.exists(checkpoint_file):
        os.remove(checkpoint_file)
        print("Checkpoint file removed")
    
    # Statistics
    print("\n" + "="*80)
    print("CLASSIFICATION SUMMARY")
    print("="*80)
    
    print("\nManual Label Distribution:")
    manual_dist = df['label'].value_counts()
    for label, count in manual_dist.items():
        percentage = (count / len(df)) * 100
        print(f"  {label}: {count:,} ({percentage:.2f}%)")
    
    print("\nModel Prediction Distribution:")
    pred_dist = df['predicted_label'].value_counts()
    for label, count in pred_dist.items():
        percentage = (count / len(df)) * 100
        print(f"  {label}: {count:,} ({percentage:.2f}%)")
    
    # Accuracy metrics
    print("\n" + "="*80)
    print("ACCURACY METRICS")
    print("="*80)
    
    total = len(df)
    matches = df['match'].sum()
    accuracy = (matches / total) * 100
    
    print(f"\nOverall Accuracy: {matches:,}/{total:,} ({accuracy:.2f}%)")
    
    # Confusion matrix
    print("\nConfusion Matrix:")
    print("-" * 40)
    confusion = pd.crosstab(
        df['label'], 
        df['predicted_label'], 
        rownames=['Actual'], 
        colnames=['Predicted'],
        margins=True
    )
    print(confusion)
    
    # Per-class accuracy
    print("\nPer-Class Metrics:")
    print("-" * 40)
    for label in df['label'].unique():
        if pd.notna(label):
            label_df = df[df['label'] == label]
            correct = (label_df['predicted_label'] == label).sum()
            total_label = len(label_df)
            class_accuracy = (correct / total_label) * 100 if total_label > 0 else 0
            print(f"{label}:")
            print(f"  Correct: {correct}/{total_label} ({class_accuracy:.2f}%)")
    
    # Misclassifications
    print("\n" + "="*80)
    print("MISCLASSIFICATIONS")
    print("="*80)
    misclassified = df[~df['match']]
    print(f"Total misclassified: {len(misclassified)}")
    
    if len(misclassified) > 0:
        print("\nMisclassification breakdown:")
        for _, row in misclassified.groupby(['label', 'predicted_label']).size().reset_index(name='count').iterrows():
            print(f"  Manual: '{row['label']}' -> Model: '{row['predicted_label']}': {row['count']} posts")
    
    print(f"\nResults saved to: {OUTPUT_FILE}")
    print("\n" + "="*80)


if __name__ == "__main__":
    try:
        classify_posts()
    except KeyboardInterrupt:
        print("\n\nClassification interrupted by user.")
        print("Progress has been saved. Run the script again to continue.")
    except Exception as e:
        print(f"\n\nERROR: {str(e)}")
        import traceback
        traceback.print_exc()

