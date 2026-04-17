import pandas as pd
import requests
import json
from tqdm import tqdm
import time
from datetime import datetime

# Configuration
LMSTUDIO_API_URL = "http://127.0.0.1:1234/v1/chat/completions"
# Model seed in LM Studio 42
MODEL_NAME = "nousresearch/hermes-4-70b"
INPUT_FILE = r"F:\repos\telegram_ml_tldr\10312025_gpt_classfication_test\subsample_labeled_posts.csv"
OUTPUT_FILE = r"F:\repos\telegram_ml_tldr\10312025_gpt_classfication_test\labeled_posts_with_predictions_v2_hermes.csv"
OUTPUT_PARQUET = r"F:\repos\telegram_ml_tldr\10312025_gpt_classfication_test\labeled_posts_with_predictions_v2_hermes.parquet"

# Improved Prompt Template - REBALANCED to fix "tldr" over-prediction
PROMPT_TEMPLATE = """You are an expert text classifier. Your task is to label the following post as either tldr (technical content) or other (non-technical/personal content).

Instructions:
1. Analyze the raw HTML content. The presence and attributes of tags (e.g., <a href="...">, <code>, <pre>) are important signals.
2. Follow the decision rubric to determine the correct label.
3. Your output must be a single word: tldr or other.
4. Do not provide any explanation, confidence score, or any other text.

--- DECISION RUBRIC ---

Label tldr if the post EXPLAINS or DESCRIBES technical content with substance:
1. Explanations of HOW algorithms, models, or systems work (not just naming them)
2. Technical announcements that include details about what was released/improved and HOW it works
3. Discussions of research papers/models WITH explanation of methods, results, or techniques
4. Code examples, mathematical notation, formulas, or architecture descriptions
5. Technical comparisons WITH specific metrics, benchmark results, or methodology details
6. Training procedures, implementation details, or technical analysis

Label other for ALL of these cases:
1. PURE LINK DROPS: Posts with ONLY a link and title/brief description, NO technical explanation
   - "Great paper: [link]", "Check this out: [link]", "Interesting: [link]"
   - Resource announcements without explanation: "Free book: [link]"
2. MENTIONS WITHOUT EXPLANATION: Just naming technical terms/models without explaining anything
   - "GPT-4 is amazing!" vs "GPT-4 uses mixture-of-experts architecture..."
3. Personal updates, opinions, rants, jokes, memes, entertainment, casual conversation
4. Event announcements, livestream notifications, administrative messages
5. Job postings, recruiting content, career advice
6. News headlines or announcements without technical substance

IMPORTANT - Common Mistakes to Avoid:
⚠️ TLDR mistakes (False Positives):
  - Just mentioning a model name is NOT enough → Must explain what it does or how
  - Links to technical resources WITHOUT explanation → Label as "other"
  - Generic praise ("this is important", "great paper") → Label as "other"
  - Short posts with only names/buzzwords → Check if there's actual explanation

⚠️ OTHER mistakes (False Negatives):
  - Short posts CAN be "tldr" if they explain technical concepts
  - Posts with links CAN be "tldr" if they ALSO contain technical explanation in the post text
  - Don't ignore posts just because they're brief

--- DECISION PROCESS (Check in order) ---

Step 1: Is this a pure link drop with no explanation?
  → YES: Label "other" (even if link seems technical)
  → NO: Continue to Step 2

Step 2: Is this personal/entertainment/administrative content?
  → YES: Label "other"
  → NO: Continue to Step 3

Step 3: Does the post EXPLAIN how something works technically?
  → YES: Label "tldr"
  → NO: Continue to Step 4

Step 4: Does it contain technical details (code, formulas, metrics, methodology)?
  → YES: Label "tldr"
  → NO: Continue to Step 5

Step 5: Does it just MENTION technical terms without explaining them?
  → YES: Label "other" (mention ≠ explanation)
  → NO: Label "tldr" (if you reach here, it likely has substance)

--- EXAMPLES ---

Example 1 - other (pure link drop):
"it's one of most important paper in RL: https://arxiv.org/paper.pdf"
Reason: Only brief praise, no explanation of what the paper contains or contributes

Example 2 - other (pure link drop):
"Free Online book about RL algorithms: https://site.com/book"
Reason: Just resource promotion, no technical content explained

Example 3 - other (mention without explanation):
"GPT-4 Omni is incredible! Can't wait to try it."
Reason: Just excitement and model name, no explanation of what it does or how

Example 4 - other (non-technical):
"Тяжёлая неделя была, давайте что ли мемотред!"
Reason: Personal update, no technical content

Example 5 - other (news headline without substance):
"OpenAI announces new model today"
Reason: Just announcement, no technical details about what's new

Example 6 - tldr (short but has explanation):
"ChatGPT scored 60% on USMLE medical test, passing threshold, surpassing previous BioGPT model"
Reason: Specific models (ChatGPT, BioGPT), benchmark (USMLE), and comparative results (60%, passing)

Example 7 - tldr (has link BUT ALSO explanation):
"Microsoft released TORA LLMs based on LLaMA 2 7B-70B for math problems. Training: generated GPT-4 trajectories, fine-tuned LLaMA, then generated new trajectories and corrected with teacher models. https://arxiv.org/paper.pdf"
Reason: Detailed training methodology explained - link is supplementary, not the only content

Example 8 - tldr (detailed explanation):
"DQN combines Q-learning with deep neural networks. Key innovation: experience replay breaks correlation between samples, separate target network stabilizes training. Learns Atari from pixels."
Reason: Algorithm explanation with specific technical mechanisms

Example 9 - tldr (technical comparison):
"GPT-4 Omni demo shows new computer vision capabilities processing images and video in real-time. Greg Brockman's 5-min video shows it reading handwritten math and describing scenes."
Reason: Specific capabilities described (CV, real-time, OCR, scene understanding)

Example 10 - tldr (implementation details):
"Fine-tuned BERT on our dataset using AdamW optimizer, learning rate 2e-5, batch size 32. Achieved 94% accuracy on validation set."
Reason: Training configuration and results with specific parameters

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
    print("POST CLASSIFICATION WITH LM STUDIO - V2 (IMPROVED PROMPT)")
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
    checkpoint_file = "classification_checkpoint_labeled_v2.csv"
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
        # Our base prompt is ~2000 chars, so we have ~14000 chars for content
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
    
    # Comparison with V1 if available
    try:
        v1_file = r"F:\repos\telegram_ml_tldr\10312025_gpt_classfication_test\labeled_posts_with_predictions.csv"
        df_v1 = pd.read_csv(v1_file)
        
        print("\n" + "="*80)
        print("COMPARISON WITH V1 RESULTS")
        print("="*80)
        
        v1_accuracy = (df_v1['match'].sum() / len(df_v1)) * 100
        v2_accuracy = accuracy
        
        print(f"\nOverall Accuracy:")
        print(f"  V1: {v1_accuracy:.2f}%")
        print(f"  V2: {v2_accuracy:.2f}%")
        print(f"  Change: {v2_accuracy - v1_accuracy:+.2f}%")
        
        # False positive comparison
        v1_fp = len(df_v1[(df_v1['label'] == 'other') & (df_v1['predicted_label'] == 'tldr')])
        v2_fp = len(df[(df['label'] == 'other') & (df['predicted_label'] == 'tldr')])
        
        print(f"\nFalse Positives (other→tldr):")
        print(f"  V1: {v1_fp:,}")
        print(f"  V2: {v2_fp:,}")
        print(f"  Change: {v2_fp - v1_fp:+,} ({((v2_fp - v1_fp) / v1_fp * 100):+.1f}%)")
        
        # Precision comparison for tldr class
        v1_tp = len(df_v1[(df_v1['label'] == 'tldr') & (df_v1['predicted_label'] == 'tldr')])
        v1_tldr_pred = len(df_v1[df_v1['predicted_label'] == 'tldr'])
        v1_precision = (v1_tp / v1_tldr_pred * 100) if v1_tldr_pred > 0 else 0
        
        v2_tp = len(df[(df['label'] == 'tldr') & (df['predicted_label'] == 'tldr')])
        v2_tldr_pred = len(df[df['predicted_label'] == 'tldr'])
        v2_precision = (v2_tp / v2_tldr_pred * 100) if v2_tldr_pred > 0 else 0
        
        print(f"\nPrecision for 'tldr' class:")
        print(f"  V1: {v1_precision:.2f}%")
        print(f"  V2: {v2_precision:.2f}%")
        print(f"  Change: {v2_precision - v1_precision:+.2f}%")
        
    except Exception as e:
        print(f"\nCould not compare with V1 results: {e}")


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