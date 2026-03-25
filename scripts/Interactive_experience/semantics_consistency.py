import spacy
import numpy as np
from typing import List, Tuple, Optional, Dict
from sklearn.metrics.pairwise import cosine_similarity
import json
import requests
import os
import re
import math
from functools import lru_cache
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# Configure proxy settings
os.environ["NO_PROXY"] = "10.105.0.47,127.0.0.1"

def generate_summary(ai_answers: list) -> str:
    """Generate a summary of the conversation history using LLM"""
    input_text = []
    for i, ai_answer in enumerate(ai_answers):
        if 'Human' in ai_answer:
            input_text.append({
                "round": i, 
                "Human": ai_answer['Human'], 
                "Assistant": ai_answer['Assistant']
            })
        else:
            input_text.append({
                "round": i, 
                "Assistant": ai_answer['Assistant']
            })
    
    # Load the prompt template
    prompt_file = "project/Talk2Code/prompt/summary.txt"
    with open(prompt_file, "r", encoding="utf-8") as f:
        system_prompt = f.read()
    
    # Call the LLM API
    OLLAMA_API_URL = "http://127.0.0.1:43210/api/chat"
    payload = {
        "model": "qwen2.5:32b",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Clarification Statement to be analyzed: {input_text}"}
        ],
        "stream": False
    }
    
    resp = requests.post(OLLAMA_API_URL, json=payload, timeout=60)
    summary = resp.json()["message"]["content"]
    
    # Clean up the response
    summary = summary.replace("```json", "")
    summary = summary.replace("```", "")
    return summary

# Global session and cache for embeddings
session = requests.Session()
_embedding_cache: Dict[str, np.ndarray] = {}

# Thread lock for cache protection
from threading import Lock
_cache_lock = Lock()

def get_embedding(text: str) -> np.ndarray:
    """Get text embedding with caching functionality"""
    # Check cache first
    with _cache_lock:
        if text in _embedding_cache:
            return _embedding_cache[text]
    
    # Handle empty or whitespace-only text
    if not text or not text.strip():
        # Return a zero vector with default dimension (1024 for bge-m3)
        embedding = np.zeros(1024, dtype=np.float32)
        with _cache_lock:
            _embedding_cache[text] = embedding
        return embedding
    
    url = "http://127.0.0.1:31434/api/embeddings"
    data = {
        "model": "bge-m3:567m",
        "prompt": text
    }
    
    try:
        response = session.post(url, json=data)
        response.raise_for_status()  # Check for HTTP errors
        embedding = np.array(response.json()["embedding"], dtype=np.float32)
        
        # Check for empty embedding
        if embedding.size == 0:
            print(f"Warning: Got empty embedding for text: '{text[:50]}...'")
            embedding = np.zeros(1024, dtype=np.float32)  # Use default dimension
        
    except Exception as e:
        print(f"Error getting embedding for text '{text[:50]}...': {e}")
        embedding = np.zeros(1024, dtype=np.float32)  # Return zero vector as fallback
    
    # Store in cache
    with _cache_lock:
        _embedding_cache[text] = embedding
    return embedding

def clear_embedding_cache():
    """Clear the embedding cache"""
    global _embedding_cache
    with _cache_lock:
        _embedding_cache.clear()

def calculate_semantic_similarity(text1: str, text2: str) -> float:
    """Calculate semantic similarity using sklearn's recommended method with embedding cache"""
    # Handle empty text cases
    if not text1 or not text1.strip():
        text1 = " "  # Use single space as default
    if not text2 or not text2.strip():
        text2 = " "  # Use single space as default
    
    # Get embeddings (will use cache automatically)
    emb1 = get_embedding(text1)
    emb2 = get_embedding(text2)
    
    # Check for empty embeddings
    if emb1.size == 0 or emb2.size == 0:
        print(f"Warning: Empty embedding detected. text1 size: {emb1.size}, text2 size: {emb2.size}")
        return 0.0
    
    # Use sklearn's cosine_similarity - recommended method
    # Need to reshape to 2D arrays
    try:
        emb1_2d = emb1.reshape(1, -1)
        emb2_2d = emb2.reshape(1, -1)
        
        # Ensure embeddings have same dimensions
        if emb1_2d.shape[1] != emb2_2d.shape[1]:
            print(f"Warning: Dimension mismatch. emb1: {emb1_2d.shape}, emb2: {emb2_2d.shape}")
            return 0.0
        
        # Calculate cosine similarity
        similarity = cosine_similarity(emb1_2d, emb2_2d)[0][0]
        
    except Exception as e:
        print(f"Error calculating similarity: {e}")
        print(f"emb1 shape: {emb1.shape}, emb2 shape: {emb2.shape}")
        return 0.0
    
    return float(similarity)

def calculate_answer_similarities(
    ai_answers: list, 
    question_ground_truth: str, 
    detailed_solution_explanation: str
) -> List[float]:
    """Calculate similarity scores between AI answers and ground truth"""
    similarity_scores = []
    accumulated_text = ""
    
    # Combine ground truth for matching
    combined_ground_truth = question_ground_truth + " " + detailed_solution_explanation
    
    for ai_answer in ai_answers:
        matching_words = ""
        accumulated_text += str(ai_answer)
        words = accumulated_text.split(" ")
        
        # Improved word matching logic
        for word in words:
            # Clean word by removing punctuation
            cleaned_word = re.sub(r'[^\w]', '', word.lower())
            if cleaned_word and len(cleaned_word) > 2:  # Only consider words longer than 2 chars
                if cleaned_word in combined_ground_truth.lower():
                    matching_words += cleaned_word + " "
        
        # If no matching words found, use part of the AI answer
        if not matching_words.strip():
            ai_text = str(ai_answer)
            if len(ai_text) > 300:
                ai_text = ai_text[0:300]  # Truncate long text
            matching_words = ai_text
        
        similarity = calculate_semantic_similarity(matching_words.strip(), question_ground_truth)
        similarity_scores.append(similarity)
    
    return similarity_scores

def process_role_model(
    role: str, 
    model: str, 
    is_benchmark: bool = False
):
    """Main processing function for a specific role-model combination"""
    # Set up file paths
    question_standardization_path = f"project/Talk2Code/interactive_evaluation/gt_question_standardization/{role}.jsonl"
    
    if is_benchmark:
        input_path = f"project/Talk2Code/evaluation_data/interaction/bench/{role}-{model}.jsonl"
        output_path = f"project/Talk2Code/evaluation_data/interaction/bench/semantics_bge_same/{role}-{model}-bench.jsonl"
    else:
        input_path = f"project/Talk2Code/evaluation_data/interaction/{model}/{role}-{model}.jsonl"
        output_path = f"project/Talk2Code/evaluation_data/interaction/{model}/semantics_bge_same/{role}-{model}.jsonl"

    # Skip if output already exists
    if os.path.exists(output_path):
        print(f"Output file already exists: {output_path}")
        return
        
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Check if input file exists
    if not os.path.exists(input_path):
        print(f"Input file not found: {input_path}")
        return

    try:
        # Load input tasks
        with open(input_path, "r") as f:
            tasks = [json.loads(line) for line in f]
        print(f"Number of tasks: {len(tasks)}")
        
        # Load question standardization data
        question_standardization_tasks_dict = {}
        if os.path.exists(question_standardization_path):
            with open(question_standardization_path, "r") as f:
                question_standardization_tasks = [json.loads(line) for line in f]
            for task in question_standardization_tasks:
                question_standardization_tasks_dict[task['task_id']] = task
        else:
            print(f"Question standardization file not found: {question_standardization_path}")
            return
            
    except Exception as e:
        print(f"Error reading input files: {e}")
        return

    results = []
    
    if is_benchmark:
        # Process benchmark tasks
        for task in tqdm(tasks):
            try:
                dialogue_history = task['dialogue']
                ai_answers = []
                for dialogue in dialogue_history:
                    tmp = {}
                    if "Human" in dialogue:
                        tmp['Human'] = dialogue['Human']
                    if "Assistant" in dialogue:
                        tmp['Assistant'] = dialogue['Assistant']
                    if tmp:  # Only add non-empty dialogues
                        ai_answers.append(tmp)
                
                if task['task_id'] not in question_standardization_tasks_dict:
                    print(f"Warning: task_id {task['task_id']} not found in standardization dict")
                    continue
                    
                similarities = calculate_answer_similarities(
                    ai_answers, 
                    question_standardization_tasks_dict[task['task_id']]['standard_programming_problem'],
                    question_standardization_tasks_dict[task['task_id']]['detailed_solution_explanation']
                )
                
                result = {
                    "task_id": task['task_id'],
                    "similarities": similarities
                }
                results.append(result)
                
            except Exception as e:
                print(f"Error processing task {task.get('task_id', 'unknown')}: {e}")
                continue
    else:
        # Process model tasks
        for task in tqdm(tasks):
            try:
                dialogue_history = task['dialogue_history']
                ai_answers = []
                tmp = {}
                for dialogue in dialogue_history:
                    if dialogue['role'] == "user":
                        tmp['Human'] = dialogue['content']
                    if dialogue['role'] == "assistant":
                        tmp['Assistant'] = dialogue['content']
                        if tmp:  # Only add non-empty dialogues
                            ai_answers.append(tmp)
                        tmp = {}
                
                if task['task_id'] not in question_standardization_tasks_dict:
                    print(f"Warning: task_id {task['task_id']} not found in standardization dict")
                    continue
                    
                similarities = calculate_answer_similarities(
                    ai_answers, 
                    question_standardization_tasks_dict[task['task_id']]['standard_programming_problem'],
                    question_standardization_tasks_dict[task['task_id']]['detailed_solution_explanation']
                )
                
                result = {
                    "task_id": task['task_id'],
                    "similarities": similarities
                }
                results.append(result)
                
            except Exception as e:
                print(f"Error processing task {task.get('task_id', 'unknown')}: {e}")
                continue

    # Write results to output file
    try:
        with open(output_path, "w") as f:
            for result in results:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
        
        print(f"Processing complete. Results saved to {output_path}. Processed {len(results)} tasks.")
        
    except Exception as e:
        print(f"Error writing output file: {e}")


if __name__ == "__main__":
    roles = ["Non-CS Major Student","Product Manager",  "Hobbyist Developer", "CS Major Student", "Software Engineer", "Senior Developer"]
    
    # Process benchmark data first
    print("Processing benchmark data...")
    for role in roles:
            try:
                print(f"Processing benchmark: {role}")
                process_role_model(
                    role=role, 
                    model="bench", 
                    is_benchmark=True
                )
            except Exception as e:
                print(f"Failed to process benchmark {role}: {e}")
    
    # Process model data
    models = [
        "deepseek-v3", "glm4:9b", "llama3.1:8b", "llama3.2:3b", "mistral:7b",
        "qwen2.5:1.5b", "qwen2.5:32b", "qwen2.5:7b", "qwen3:14b", "deepseek-r1",
        "gemma3:27b", "gpt-4o", "llama3.2:1b", "llama3.3:70b", "qwen2.5:0.5b",
        "qwen2.5:14b", "qwen2.5:3b", "qwen3-235b-a22b", "qwen3:8b"
    ]
    
    print("Processing model data...")
    for role in roles:
        for model in models:
            try:
                print(f"Processing model: {role} - {model}")
                process_role_model(
                    role=role, 
                    model=model
                )
            except Exception as e:
                print(f"Failed to process model {role}-{model}: {e}")