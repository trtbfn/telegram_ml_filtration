# -*- coding: utf-8 -*-
"""Self-Supervised Post Labels using EssentialAI/rnj-1-instruct

This script:
1. Loads posts from parquet file
2. Generates self-supervised labels using LLM
3. Extracts hidden state embeddings for labels
4. Clusters labels using cosine similarity
5. Assigns cluster names based on nearest label to centroid

Features:
- Caching for each stage (labels, embeddings, clusters)
- Handles BFloat16 conversion properly
- Handles zero vectors in clustering
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass, field
from tqdm import tqdm
import warnings
import json
import pickle
warnings.filterwarnings("ignore")


# ============================================
# Configuration
# ============================================

@dataclass
class Config:
    model_name: str = "EssentialAI/rnj-1-instruct"
    parquet_path: str = "02122025_esitmation/test_tldr.parquet"
    post_column: str = "post"
    max_post_length: int = 512  # Truncate long posts
    max_new_tokens: int = 15  # For label generation
    batch_size: int = 1  # Process one at a time for hidden states
    n_clusters: int = 10  # Target number of clusters (hint)
    min_cluster_size: int = 5  # Minimum samples per cluster
    layer_index: int = -1  # Which hidden layer to use (-1 = last)
    device: str = "auto"
    
    # KNN clustering parameters
    k_neighbors: int = 10  # Number of neighbors for KNN graph
    similarity_threshold: float = 0.80  # Higher threshold = more clusters
    use_mutual_knn: bool = True  # Only connect if mutual neighbors
    
    # Output paths
    output_dir: str = "12102025_labeling/cache"
    output_path: str = "12102025_labeling/labeled_posts_with_clusters.parquet"
    
    # Cache paths (will be set in __post_init__)
    labels_cache_path: str = field(default="", init=False)
    embeddings_cache_path: str = field(default="", init=False)
    clusters_cache_path: str = field(default="", init=False)
    
    def __post_init__(self):
        # Create cache directory
        cache_dir = Path(self.output_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Set cache paths
        self.labels_cache_path = str(cache_dir / "labels_cache.json")
        self.embeddings_cache_path = str(cache_dir / "embeddings_cache.npy")
        self.clusters_cache_path = str(cache_dir / "clusters_cache.pkl")


# ============================================
# Caching Utilities
# ============================================

def load_labels_cache(config: Config) -> Tuple[Optional[List[str]], Optional[int]]:
    """Load cached labels if available."""
    cache_path = Path(config.labels_cache_path)
    if cache_path.exists():
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            labels = data.get('labels', [])
            last_idx = data.get('last_processed_idx', len(labels) - 1)
            print(f"Loaded {len(labels)} cached labels (last idx: {last_idx})")
            return labels, last_idx
        except Exception as e:
            print(f"Error loading labels cache: {e}")
    return None, None


def save_labels_cache(labels: List[str], last_idx: int, config: Config):
    """Save labels to cache."""
    cache_path = Path(config.labels_cache_path)
    data = {
        'labels': labels,
        'last_processed_idx': last_idx
    }
    with open(cache_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(labels)} labels to cache")


def load_embeddings_cache(config: Config) -> Optional[np.ndarray]:
    """Load cached embeddings if available."""
    cache_path = Path(config.embeddings_cache_path)
    if cache_path.exists():
        try:
            embeddings = np.load(cache_path)
            print(f"Loaded cached embeddings with shape: {embeddings.shape}")
            return embeddings
        except Exception as e:
            print(f"Error loading embeddings cache: {e}")
    return None


def save_embeddings_cache(embeddings: np.ndarray, config: Config):
    """Save embeddings to cache."""
    cache_path = Path(config.embeddings_cache_path)
    np.save(cache_path, embeddings)
    print(f"Saved embeddings to cache: {embeddings.shape}")


def load_clusters_cache(config: Config) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Dict[int, str]]]:
    """Load cached clusters if available."""
    cache_path = Path(config.clusters_cache_path)
    if cache_path.exists():
        try:
            with open(cache_path, 'rb') as f:
                data = pickle.load(f)
            cluster_labels = data['cluster_labels']
            cluster_centers = data['cluster_centers']
            cluster_names = data['cluster_names']
            print(f"Loaded cached clusters: {len(set(cluster_labels))} clusters")
            return cluster_labels, cluster_centers, cluster_names
        except Exception as e:
            print(f"Error loading clusters cache: {e}")
    return None, None, None


def save_clusters_cache(cluster_labels: np.ndarray, cluster_centers: np.ndarray, 
                        cluster_names: Dict[int, str], config: Config):
    """Save clusters to cache."""
    cache_path = Path(config.clusters_cache_path)
    data = {
        'cluster_labels': cluster_labels,
        'cluster_centers': cluster_centers,
        'cluster_names': cluster_names
    }
    with open(cache_path, 'wb') as f:
        pickle.dump(data, f)
    print(f"Saved clusters to cache")


# ============================================
# Model Loading
# ============================================

def load_model_and_tokenizer(config: Config):
    """Load the EssentialAI/rnj-1-instruct model and tokenizer."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    
    print(f"Loading model: {config.model_name}")
    
    # Device + dtype selection
    if torch.cuda.is_available():
        major_cc, _ = torch.cuda.get_device_capability(0)
        if major_cc >= 8:
            dtype = torch.bfloat16
        else:
            dtype = torch.float16
        device_map = "auto"
    else:
        dtype = torch.float32
        device_map = "cpu"
    
    print(f"Using dtype: {dtype}, device_map: {device_map}")
    
    tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        dtype=dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    
    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    device = next(model.parameters()).device
    model.eval()
    print(f"Model loaded on device: {device}")
    
    return model, tokenizer, device, dtype


# ============================================
# Label Generation with Hidden States
# ============================================

@dataclass
class LabelResult:
    """Result of label generation for a single post."""
    post_text: str
    generated_label: str
    label_hidden_embedding: np.ndarray  # Mean hidden state for label tokens
    label_tokens: List[str]
    
    
def build_labeling_prompt(post_text: str) -> str:
    """Build a prompt for generating a self-supervised label."""
    prompt = f"""Classify the following post with a single topic label (1-3 words):

Post: {post_text}

Topic label:"""
    return prompt


def tensor_to_numpy_safe(tensor: torch.Tensor) -> np.ndarray:
    """Safely convert tensor to numpy, handling BFloat16."""
    # Always convert to float32 before numpy conversion
    return tensor.detach().cpu().float().numpy()


def generate_label_with_hidden_states(
    post_text: str,
    model,
    tokenizer,
    device,
    config: Config,
) -> LabelResult:
    """
    Generate a self-supervised label for a post and extract hidden state embeddings.
    
    Returns:
        LabelResult with label text and hidden embedding (mean of label token hidden states)
    """
    # Truncate post if too long
    truncated_post = post_text[:config.max_post_length]
    
    # Build prompt
    prompt = build_labeling_prompt(truncated_post)
    
    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    prompt_length = inputs["input_ids"].shape[1]
    
    # Generate with hidden states output
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=config.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            return_dict_in_generate=True,
            output_hidden_states=True,
        )
    
    # Get generated token IDs (excluding prompt)
    generated_ids = outputs.sequences[0, prompt_length:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    
    # Clean up the label - take first line, remove extra whitespace
    generated_label = generated_text.split("\n")[0].strip()
    if not generated_label:
        generated_label = "unknown"
    
    # Extract hidden states for generated tokens
    label_embeddings = []
    label_tokens = []
    
    if hasattr(outputs, 'hidden_states') and outputs.hidden_states:
        for step_idx, step_hidden in enumerate(outputs.hidden_states):
            if step_hidden is None:
                continue
            # Get the specified layer (default: last layer = -1)
            layer_hidden = step_hidden[config.layer_index]  # (batch, seq, hidden_dim)
            # Get the last token's hidden state - use safe conversion
            token_hidden = tensor_to_numpy_safe(layer_hidden[0, -1, :])
            label_embeddings.append(token_hidden)
            
            # Get token text for this step
            if step_idx < len(generated_ids):
                token_text = tokenizer.decode([generated_ids[step_idx]])
                label_tokens.append(token_text)
    
    # Compute mean embedding for multi-token labels
    if label_embeddings:
        label_hidden_embedding = np.mean(label_embeddings, axis=0).astype(np.float32)
    else:
        # Fallback: run forward pass to get embeddings
        label_hidden_embedding = get_text_embedding_fallback(
            generated_label, model, tokenizer, device, config
        )
    
    return LabelResult(
        post_text=truncated_post,
        generated_label=generated_label,
        label_hidden_embedding=label_hidden_embedding,
        label_tokens=label_tokens,
    )


def get_text_embedding_fallback(
    text: str,
    model,
    tokenizer,
    device,
    config: Config,
) -> np.ndarray:
    """Fallback method to get embedding for text by running forward pass."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    
    # Get last layer hidden states and mean pool - use safe conversion
    hidden_states = outputs.hidden_states[config.layer_index]  # (batch, seq, hidden_dim)
    mean_embedding = tensor_to_numpy_safe(hidden_states[0].mean(dim=0))
    
    return mean_embedding.astype(np.float32)


# ============================================
# Batch Processing with Caching
# ============================================

def process_posts(
    posts: List[str],
    model,
    tokenizer,
    device,
    config: Config,
) -> Tuple[List[str], np.ndarray]:
    """
    Process all posts to generate labels and extract hidden embeddings.
    Supports resuming from cache.
    
    Returns:
        Tuple of (labels list, embeddings array of shape (n_posts, hidden_dim))
    """
    # Try to load from cache
    cached_labels, last_idx = load_labels_cache(config)
    cached_embeddings = load_embeddings_cache(config)
    
    # Check if cache is complete
    if (cached_labels is not None and 
        cached_embeddings is not None and 
        len(cached_labels) == len(posts) and
        cached_embeddings.shape[0] == len(posts)):
        print("Using complete cache - skipping label generation")
        return cached_labels, cached_embeddings
    
    # Initialize or resume from cache
    if cached_labels is not None and cached_embeddings is not None:
        labels = cached_labels
        embeddings = list(cached_embeddings)
        start_idx = last_idx + 1 if last_idx is not None else len(labels)
        print(f"Resuming from index {start_idx}")
    else:
        labels = []
        embeddings = []
        start_idx = 0
    
    # Get hidden_dim for zero embeddings
    hidden_dim = model.config.hidden_size
    
    print(f"Processing {len(posts)} posts (starting from {start_idx})...")
    
    # Process remaining posts
    save_every = 50  # Save cache every N posts
    
    for i in tqdm(range(start_idx, len(posts)), desc="Generating labels", initial=start_idx, total=len(posts)):
        post = posts[i]
        try:
            result = generate_label_with_hidden_states(
                post, model, tokenizer, device, config
            )
            labels.append(result.generated_label)
            embeddings.append(result.label_hidden_embedding)
        except Exception as e:
            print(f"\nError processing post {i}: {e}")
            labels.append("error")
            # Use small random embedding instead of zeros to avoid clustering issues
            random_embedding = np.random.randn(hidden_dim).astype(np.float32) * 0.01
            embeddings.append(random_embedding)
        
        # Periodically save cache
        if (i + 1) % save_every == 0:
            embeddings_array = np.stack(embeddings, axis=0).astype(np.float32)
            save_labels_cache(labels, i, config)
            save_embeddings_cache(embeddings_array, config)
    
    # Final save
    embeddings_array = np.stack(embeddings, axis=0).astype(np.float32)
    save_labels_cache(labels, len(posts) - 1, config)
    save_embeddings_cache(embeddings_array, config)
    
    print(f"Generated {len(labels)} labels with embeddings shape: {embeddings_array.shape}")
    
    return labels, embeddings_array


# ============================================
# Clustering (KNN-based)
# ============================================

def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-9) -> float:
    """Compute cosine similarity between two vectors."""
    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)
    if a_norm < eps or b_norm < eps:
        return 0.0
    return float(np.dot(a / a_norm, b / b_norm))


def compute_cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity matrix."""
    from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine
    return sklearn_cosine(embeddings)


def fix_zero_vectors(embeddings: np.ndarray, eps: float = 1e-9) -> Tuple[np.ndarray, List[int]]:
    """
    Fix zero vectors by replacing them with small random vectors.
    Returns fixed embeddings and list of indices that were fixed.
    """
    norms = np.linalg.norm(embeddings, axis=1)
    zero_mask = norms < eps
    zero_indices = np.where(zero_mask)[0].tolist()
    
    if len(zero_indices) > 0:
        print(f"Fixing {len(zero_indices)} zero vectors")
        embeddings_fixed = embeddings.copy()
        for idx in zero_indices:
            # Replace with small random vector
            embeddings_fixed[idx] = np.random.randn(embeddings.shape[1]).astype(np.float32) * 0.01
        return embeddings_fixed, zero_indices
    
    return embeddings, []


def build_knn_graph(
    embeddings: np.ndarray,
    k: int = 10,
    metric: str = "cosine",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build KNN graph using sklearn or FAISS.
    
    Returns:
        Tuple of (distances, indices) arrays of shape (n_samples, k)
    """
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import normalize
    
    # Normalize for cosine similarity
    embeddings_normalized = normalize(embeddings)
    
    # Try FAISS first (faster for large datasets)
    try:
        import faiss
        print(f"Using FAISS for KNN (k={k})")
        
        # FAISS uses L2 distance on normalized vectors = 2*(1 - cosine_sim)
        d = embeddings_normalized.shape[1]
        index = faiss.IndexFlatIP(d)  # Inner product = cosine on normalized vectors
        index.add(embeddings_normalized.astype(np.float32))
        
        # Search for k+1 neighbors (first one is the point itself)
        similarities, indices = index.search(embeddings_normalized.astype(np.float32), k + 1)
        
        # Remove self-match (first column)
        indices = indices[:, 1:]
        similarities = similarities[:, 1:]
        
        # Convert similarity to distance
        distances = 1 - similarities
        
        return distances, indices
        
    except ImportError:
        print(f"FAISS not available, using sklearn NearestNeighbors (k={k})")
        
        # Use sklearn's NearestNeighbors with cosine metric
        nn = NearestNeighbors(n_neighbors=k + 1, metric='cosine', algorithm='brute')
        nn.fit(embeddings_normalized)
        distances, indices = nn.kneighbors(embeddings_normalized)
        
        # Remove self-match
        distances = distances[:, 1:]
        indices = indices[:, 1:]
        
        return distances, indices


def knn_clustering(
    embeddings: np.ndarray,
    k: int = 10,
    similarity_threshold: float = 0.7,
    min_cluster_size: int = 3,
    use_mutual_knn: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, List[int]]]:
    """
    Cluster embeddings using KNN-based graph clustering.
    
    Approach:
    1. Build KNN graph
    2. Create adjacency graph with edges for mutual nearest neighbors above threshold
    3. Find connected components as initial clusters
    4. Merge small clusters into nearest larger cluster
    
    Args:
        use_mutual_knn: If True, only connect i-j if both are in each other's top-k.
                       This creates more distinct clusters.
    
    Returns:
        Tuple of (cluster_labels, cluster_centers, cluster_members_dict)
    """
    from sklearn.preprocessing import normalize
    from collections import defaultdict
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    
    print(f"Building KNN graph with k={k}, similarity_threshold={similarity_threshold}, mutual_knn={use_mutual_knn}")
    
    # Fix zero vectors
    embeddings_fixed, _ = fix_zero_vectors(embeddings)
    embeddings_normalized = normalize(embeddings_fixed)
    
    n_samples = len(embeddings)
    
    # Build KNN graph
    distances, indices = build_knn_graph(embeddings_fixed, k=k)
    
    # Convert distances to similarities (cosine distance = 1 - cosine_sim)
    similarities = 1 - distances
    
    # Build neighbor sets for mutual KNN check
    neighbor_sets = {}
    if use_mutual_knn:
        for i in range(n_samples):
            neighbor_sets[i] = set(indices[i].tolist())
    
    # Build sparse adjacency matrix for connected components
    # Only include edges where similarity > threshold (and mutual if enabled)
    rows = []
    cols = []
    data = []
    
    for i in range(n_samples):
        for j_idx in range(k):
            j = indices[i, j_idx]
            sim = similarities[i, j_idx]
            
            if sim >= similarity_threshold:
                # Check mutual KNN condition
                if use_mutual_knn:
                    if i in neighbor_sets.get(j, set()):
                        # Mutual neighbors - add edge
                        rows.append(i)
                        cols.append(j)
                        data.append(sim)
                else:
                    rows.append(i)
                    cols.append(j)
                    data.append(sim)
    
    print(f"Created {len(rows)} edges (mutual_knn={use_mutual_knn}, threshold={similarity_threshold})")
    
    # Create symmetric adjacency matrix
    adj_matrix = sp.csr_matrix((data, (rows, cols)), shape=(n_samples, n_samples))
    adj_matrix = adj_matrix + adj_matrix.T  # Make symmetric
    adj_matrix.data = np.clip(adj_matrix.data, 0, 1)  # Clip to [0, 1]
    
    # Find connected components
    n_components, component_labels = connected_components(adj_matrix, directed=False)
    print(f"Found {n_components} connected components")
    
    # Count cluster sizes
    cluster_sizes = defaultdict(int)
    for label in component_labels:
        cluster_sizes[label] += 1
    
    # Identify small clusters (below min_cluster_size)
    small_clusters = {c for c, size in cluster_sizes.items() if size < min_cluster_size}
    large_clusters = {c for c, size in cluster_sizes.items() if size >= min_cluster_size}
    
    print(f"Large clusters: {len(large_clusters)}, Small clusters to merge: {len(small_clusters)}")
    
    # Compute centers for large clusters
    large_cluster_centers = {}
    for cluster_id in large_clusters:
        mask = component_labels == cluster_id
        center = embeddings_normalized[mask].mean(axis=0)
        center = center / (np.linalg.norm(center) + 1e-9)
        large_cluster_centers[cluster_id] = center
    
    # Reassign small clusters to nearest large cluster
    final_labels = component_labels.copy()
    
    if large_clusters and small_clusters:
        large_cluster_list = list(large_clusters)
        large_centers_array = np.stack([large_cluster_centers[c] for c in large_cluster_list])
        
        for small_cluster_id in small_clusters:
            # Find points in this small cluster
            small_mask = component_labels == small_cluster_id
            small_indices = np.where(small_mask)[0]
            
            # Compute centroid of small cluster
            small_center = embeddings_normalized[small_mask].mean(axis=0)
            small_center = small_center / (np.linalg.norm(small_center) + 1e-9)
            
            # Find nearest large cluster
            sims = large_centers_array @ small_center
            nearest_idx = np.argmax(sims)
            nearest_large_cluster = large_cluster_list[nearest_idx]
            
            # Reassign all points
            for idx in small_indices:
                final_labels[idx] = nearest_large_cluster
    
    # Relabel clusters to be consecutive 0, 1, 2, ...
    unique_labels = sorted(set(final_labels))
    label_mapping = {old: new for new, old in enumerate(unique_labels)}
    final_labels = np.array([label_mapping[l] for l in final_labels])
    
    n_final_clusters = len(unique_labels)
    print(f"Final number of clusters: {n_final_clusters}")
    
    # Compute final cluster centers and member lists
    cluster_centers = []
    cluster_members = {}
    
    for cluster_id in range(n_final_clusters):
        mask = final_labels == cluster_id
        member_indices = np.where(mask)[0].tolist()
        cluster_members[cluster_id] = member_indices
        
        center = embeddings_normalized[mask].mean(axis=0)
        center = center / (np.linalg.norm(center) + 1e-9)
        cluster_centers.append(center)
    
    cluster_centers = np.stack(cluster_centers, axis=0)
    
    return final_labels, cluster_centers, cluster_members


def cluster_embeddings(
    embeddings: np.ndarray,
    n_clusters: int,
    min_cluster_size: int = 3,
    k_neighbors: int = 10,
    similarity_threshold: float = 0.80,
    use_mutual_knn: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cluster embeddings using KNN-based approach.
    
    Args:
        embeddings: Array of shape (n_samples, hidden_dim)
        n_clusters: Target number of clusters (used as hint)
        min_cluster_size: Minimum points per cluster
        k_neighbors: Number of neighbors for KNN graph
        similarity_threshold: Cosine similarity threshold for connecting points
        use_mutual_knn: If True, only connect if mutual neighbors
    
    Returns:
        Tuple of (cluster_labels, cluster_centers)
    """
    # Use KNN-based clustering
    cluster_labels, cluster_centers, cluster_members = knn_clustering(
        embeddings,
        k=k_neighbors,
        similarity_threshold=similarity_threshold,
        min_cluster_size=min_cluster_size,
        use_mutual_knn=use_mutual_knn,
    )
    
    return cluster_labels, cluster_centers


def assign_cluster_names(
    labels: List[str],
    embeddings: np.ndarray,
    cluster_labels: np.ndarray,
    cluster_centers: np.ndarray,
) -> Tuple[Dict[int, str], Dict[int, List[str]]]:
    """
    Assign a name to each cluster based on the self-supervised label
    that is nearest to the cluster centroid.
    
    Also gathers all unique labels in each cluster as a set.
    
    Returns:
        Tuple of:
        - Dict mapping cluster_id -> cluster_name (representative label)
        - Dict mapping cluster_id -> list of all unique labels in cluster
    """
    from sklearn.preprocessing import normalize
    from collections import Counter
    
    # Fix zero vectors
    embeddings_fixed, _ = fix_zero_vectors(embeddings)
    embeddings_normalized = normalize(embeddings_fixed)
    
    cluster_names = {}
    cluster_label_sets = {}
    
    for cluster_id in range(len(cluster_centers)):
        center = cluster_centers[cluster_id]
        
        # Get indices of samples in this cluster
        cluster_mask = cluster_labels == cluster_id
        cluster_indices = np.where(cluster_mask)[0]
        
        if len(cluster_indices) == 0:
            cluster_names[cluster_id] = f"cluster_{cluster_id}"
            cluster_label_sets[cluster_id] = []
            continue
        
        # Gather all labels in this cluster
        all_labels_in_cluster = [labels[idx] for idx in cluster_indices if labels[idx] != "error"]
        unique_labels = list(set(all_labels_in_cluster))
        cluster_label_sets[cluster_id] = unique_labels
        
        # Find the sample nearest to centroid (by cosine similarity)
        best_idx = None
        best_sim = -1
        
        for idx in cluster_indices:
            # Skip error labels
            if labels[idx] == "error":
                continue
            sim = cosine_similarity(embeddings_normalized[idx], center)
            if sim > best_sim:
                best_sim = sim
                best_idx = idx
        
        if best_idx is not None:
            cluster_names[cluster_id] = labels[best_idx]
        else:
            # Fall back to first non-error label in cluster
            for idx in cluster_indices:
                if labels[idx] != "error":
                    cluster_names[cluster_id] = labels[idx]
                    break
            else:
                cluster_names[cluster_id] = f"cluster_{cluster_id}"
    
    return cluster_names, cluster_label_sets


# ============================================
# Analysis and Reporting
# ============================================

def analyze_clusters(
    labels: List[str],
    cluster_labels: np.ndarray,
    cluster_names: Dict[int, str],
    cluster_label_sets: Dict[int, List[str]],
    embeddings: np.ndarray,
):
    """Print cluster analysis report with KNN-gathered label sets."""
    from sklearn.preprocessing import normalize
    from collections import Counter
    
    # Fix zero vectors
    embeddings_fixed, _ = fix_zero_vectors(embeddings)
    embeddings_normalized = normalize(embeddings_fixed)
    
    print("\n" + "=" * 80)
    print("KNN-BASED CLUSTER ANALYSIS")
    print("=" * 80)
    
    n_clusters = len(cluster_names)
    
    for cluster_id in range(n_clusters):
        cluster_mask = cluster_labels == cluster_id
        cluster_size = cluster_mask.sum()
        
        print(f"\n{'='*60}")
        print(f"CLUSTER {cluster_id}: '{cluster_names[cluster_id]}'")
        print(f"{'='*60}")
        print(f"Size: {cluster_size} posts")
        print(f"Unique labels in cluster: {len(cluster_label_sets.get(cluster_id, []))}")
        
        # Get all unique labels in this cluster with counts
        cluster_labels_list = [labels[i] for i in np.where(cluster_mask)[0]]
        label_counts = Counter(cluster_labels_list)
        
        print("\nTop labels (by frequency):")
        for label, count in label_counts.most_common(10):
            print(f"  [{count:3d}] {label}")
        
        # Show the gathered label set
        label_set = cluster_label_sets.get(cluster_id, [])
        if label_set:
            print(f"\nLabel set (all {len(label_set)} unique labels gathered by KNN):")
            # Show first 15 unique labels
            for lbl in label_set[:15]:
                print(f"  • {lbl}")
            if len(label_set) > 15:
                print(f"  ... and {len(label_set) - 15} more")
        
        # Compute intra-cluster similarity
        if cluster_size > 1:
            cluster_emb = embeddings_normalized[cluster_mask]
            sim_matrix = compute_cosine_similarity_matrix(cluster_emb)
            # Get upper triangle (excluding diagonal)
            triu_indices = np.triu_indices(cluster_size, k=1)
            if len(triu_indices[0]) > 0:
                mean_sim = sim_matrix[triu_indices].mean()
                min_sim = sim_matrix[triu_indices].min()
                max_sim = sim_matrix[triu_indices].max()
                print(f"\nIntra-cluster similarity: mean={mean_sim:.4f}, min={min_sim:.4f}, max={max_sim:.4f}")
    
    # Compute inter-cluster distances
    print("\n" + "=" * 80)
    print("INTER-CLUSTER SIMILARITY (centroid-based)")
    print("=" * 80)
    
    cluster_centers_list = []
    for cluster_id in range(n_clusters):
        cluster_mask = cluster_labels == cluster_id
        if cluster_mask.sum() > 0:
            center = embeddings_normalized[cluster_mask].mean(axis=0)
            center_norm = np.linalg.norm(center)
            if center_norm > 1e-9:
                center = center / center_norm
            cluster_centers_list.append(center)
    
    if cluster_centers_list:
        cluster_centers_arr = np.stack(cluster_centers_list, axis=0)
        inter_sim_matrix = compute_cosine_similarity_matrix(cluster_centers_arr)
        
        print("\nCluster similarity matrix:")
        # Header
        header = "      " + " ".join([f"C{i:5d}" for i in range(len(cluster_centers_list))])
        print(header)
        for i in range(len(cluster_centers_list)):
            row = [f"{inter_sim_matrix[i, j]:.3f}" for j in range(len(cluster_centers_list))]
            print(f"C{i:4d} [{', '.join(row)}]")


# ============================================
# Main Pipeline
# ============================================

def main():
    config = Config()
    
    # Load data
    print(f"Loading data from: {config.parquet_path}")
    df = pd.read_parquet(config.parquet_path)
    print(f"Loaded {len(df)} posts")
    
    posts = df[config.post_column].tolist()
    
    # Try to load clusters from cache first
    cached_cluster_labels, cached_cluster_centers, cached_cluster_names = load_clusters_cache(config)
    cached_labels, _ = load_labels_cache(config)
    cached_embeddings = load_embeddings_cache(config)
    
    # Check if we have cached labels and embeddings (but always re-cluster with KNN)
    if (cached_labels is not None and
        cached_embeddings is not None and
        len(cached_labels) == len(posts)):
        
        print("Using cached labels and embeddings")
        labels = cached_labels
        embeddings = cached_embeddings
    else:
        # Need to generate labels/embeddings
        # Load model
        model, tokenizer, device, dtype = load_model_and_tokenizer(config)
        
        # Generate labels with hidden embeddings (with caching)
        labels, embeddings = process_posts(posts, model, tokenizer, device, config)
        
        # Free up GPU memory
        del model
        torch.cuda.empty_cache()
    
    # Always run KNN clustering (fast operation)
    print("\nRunning KNN-based clustering...")
    cluster_labels_arr, cluster_centers = cluster_embeddings(
        embeddings, 
        config.n_clusters, 
        config.min_cluster_size,
        k_neighbors=config.k_neighbors,
        similarity_threshold=config.similarity_threshold,
        use_mutual_knn=config.use_mutual_knn,
    )
    
    # Assign cluster names and gather label sets
    cluster_names, cluster_label_sets = assign_cluster_names(
        labels, embeddings, cluster_labels_arr, cluster_centers
    )
    
    # Save clusters cache
    save_clusters_cache(cluster_labels_arr, cluster_centers, cluster_names, config)
    
    # Add labels to dataframe
    df["self_supervised_label"] = labels
    
    # Add cluster info to dataframe
    df["cluster_id"] = cluster_labels_arr
    df["cluster_name"] = [cluster_names[cid] for cid in cluster_labels_arr]
    
    # Analyze clusters
    analyze_clusters(labels, cluster_labels_arr, cluster_names, cluster_label_sets, embeddings)
    
    # Save embeddings separately (they're large)
    embeddings_path = config.output_path.replace(".parquet", "_embeddings.npy")
    np.save(embeddings_path, embeddings)
    print(f"\nSaved embeddings to: {embeddings_path}")
    
    # Save results
    df.to_parquet(config.output_path)
    print(f"Saved results to: {config.output_path}")
    
    # Also save as CSV for easy viewing
    csv_path = config.output_path.replace(".parquet", ".csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved CSV to: {csv_path}")
    
    # Print sample results
    print("\n" + "=" * 80)
    print("SAMPLE RESULTS")
    print("=" * 80)
    
    for cluster_id in sorted(df["cluster_id"].unique())[:5]:
        print(f"\n--- Cluster {cluster_id}: '{cluster_names[cluster_id]}' ---")
        subset = df[df["cluster_id"] == cluster_id].head(3)
        for _, row in subset.iterrows():
            post_preview = row[config.post_column][:100] + "..." if len(row[config.post_column]) > 100 else row[config.post_column]
            print(f"  Post: {post_preview}")
            print(f"  Label: {row['self_supervised_label']}")
            print()
    
    return df, labels, embeddings, cluster_labels_arr, cluster_names


if __name__ == "__main__":
    main()
