import spacy
import numpy as np
from typing import List, Tuple, Optional, Dict
from sklearn.metrics.pairwise import cosine_similarity
from scipy.special import betainc
import json
import requests
import os
import re
from tqdm import tqdm
import concurrent.futures
from threading import Lock
import time
from functools import lru_cache

os.environ["NO_PROXY"] = "10.105.0.47,127.0.0.1,10.104.2.60"

# Initialize ground truth entities dictionary
gt_entities_dict = {}

# Load ground truth entities
for role in ["Non-CS Major Student","Product Manager",  "Hobbyist Developer", "CS Major Student", "Software Engineer", "Senior Developer"]:
    gt_file = f"project/Talk2Code/interactive_evaluation/gt_entities_50/{role}.jsonl"
    if not os.path.exists(gt_file):
        continue
    with open(gt_file, 'r', encoding='utf-8') as file:
        gt_entities = [json.loads(line) for line in file]
    for gt_entity in gt_entities:
        gt_entities_dict[gt_entity['task_id']] = gt_entity['entities']

# Global word cache for entity extraction
word_cache = {}
word_cache_lock = Lock()

# Load English language model for NLP processing
nlp = spacy.load("en_core_web_sm")

def extract_entities(text):
    """Extract named entities using spaCy"""
    doc = nlp(text)
    entities = [ent.text for ent in doc.ents]
    return entities

class SessionPool:
    """Connection pool for managing HTTP sessions"""
    def __init__(self, pool_size=10):
        self.sessions = []
        self.lock = Lock()
        for _ in range(pool_size):
            session = requests.Session()
            # Configure connection pooling
            session.mount('http://', requests.adapters.HTTPAdapter(
                pool_connections=10, 
                pool_maxsize=20,
                max_retries=3
            ))
            session.mount('https://', requests.adapters.HTTPAdapter(
                pool_connections=10, 
                pool_maxsize=20,
                max_retries=3
            ))
            self.sessions.append(session)
    
    def get_session(self):
        """Get a session from the pool"""
        with self.lock:
            if self.sessions:
                return self.sessions.pop()
            else:
                # Create new session if pool is empty
                session = requests.Session()
                session.mount('http://', requests.adapters.HTTPAdapter(
                    pool_connections=10, 
                    pool_maxsize=20,
                    max_retries=3
                ))
                session.mount('https://', requests.adapters.HTTPAdapter(
                    pool_connections=10, 
                    pool_maxsize=20,
                    max_retries=3
                ))
                return session
    
    def return_session(self, session):
        """Return a session to the pool"""
        with self.lock:
            self.sessions.append(session)

# Global session pool instance
session_pool = SessionPool(pool_size=20)

# Global embedding cache with thread safety
_embedding_cache: Dict[str, np.ndarray] = {}
_cache_lock = Lock()

def extract_entities_ollama_concurrent(text, model="qwen2.5:7b", timeout=600, max_retries=3):
    """Concurrent entity extraction with retry mechanism"""
    prompt_file = "project/Talk2Code/prompt/NER_AI.txt"
    with open(prompt_file, "r", encoding="utf-8") as f:
        system_prompt = f.read()
    
    OLLAMA_API_URL = "http://10.104.2.60:41314/api/chat"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Clarification Statement to be analyzed: {text}"}
        ],
        "stream": False
    }
    
    session = session_pool.get_session()
    
    for retry in range(max_retries):
        try:
            resp = session.post(OLLAMA_API_URL, json=payload, timeout=timeout)
            resp.raise_for_status()
            
            entities = resp.json()["message"]["content"]
            entities = entities.replace("```json", "").replace("```", "")
            
            try:
                matches = re.findall(r'\[".*?"(?:, ".*?")*\]', entities)
                entities = json.loads(matches[0])
                session_pool.return_session(session)
                return entities
            except (json.JSONDecodeError, IndexError):
                if retry == max_retries - 1:
                    print(f"JSON parsing failed (retry {retry+1}/{max_retries}): {entities}")
                    session_pool.return_session(session)
                    return []
                time.sleep(0.5)  # Short delay before retry
                
        except requests.exceptions.RequestException as e:
            if retry == max_retries - 1:
                print(f"Request failed (retry {retry+1}/{max_retries}): {e}")
                session_pool.return_session(session)
                return []
            time.sleep(1)  # Delay before retry
    
    session_pool.return_session(session)
    return []

def get_embedding_concurrent(text: str, timeout=300, max_retries=3) -> np.ndarray:
    """Get text embedding with caching and retry mechanism"""
    if not text.strip():  # Return zero vector for empty text
        return np.zeros(1024, dtype=np.float32)
    
    # Check cache first
    with _cache_lock:
        if text in _embedding_cache:
            return _embedding_cache[text]
    
    url = "http://10.104.2.60:41314/api/embeddings"
    data = {
        "model": "bge-m3:567m",
        "prompt": text
    }
    
    session = session_pool.get_session()
    
    for retry in range(max_retries):
        try:
            response = session.post(url, json=data, timeout=timeout)
            response.raise_for_status()
            
            embedding = np.array(response.json()["embedding"], dtype=np.float32)
            
            # Store in cache
            with _cache_lock:
                _embedding_cache[text] = embedding
            
            session_pool.return_session(session)
            return embedding
            
        except requests.exceptions.RequestException as e:
            if retry == max_retries - 1:
                print(f"Failed to get embedding (retry {retry+1}/{max_retries}): {e}")
                session_pool.return_session(session)
                return np.zeros(1024, dtype=np.float32)  # Fallback to zero vector
            time.sleep(0.5)
    
    session_pool.return_session(session)
    return np.zeros(1024, dtype=np.float32)

def clear_embedding_cache():
    """Clear the embedding cache"""
    global _embedding_cache
    with _cache_lock:
        _embedding_cache.clear()

@lru_cache(maxsize=10000)
def get_ent_embedding_cached(phrase: str) -> Optional[np.ndarray]:
    """Get cached entity embedding"""
    doc = nlp(phrase.strip())
    
    # Collect all tokens with vectors
    vectors = []
    for token in doc:
        if token.has_vector and not token.is_stop and not token.is_punct:
            vectors.append(token.vector)
    
    if len(vectors) == 0:
        return None
    
    # Return average vector
    embedding = np.mean(vectors, axis=0)
    return embedding

def cosine_similarity_score(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
    """Calculate cosine similarity between two embeddings"""
    if embedding1 is None or embedding2 is None:
        return 0.0
    
    # Reshape for sklearn compatibility
    emb1 = embedding1.reshape(1, -1)
    emb2 = embedding2.reshape(1, -1)
    
    similarity = cosine_similarity(emb1, emb2)[0][0]
    return float(similarity)

def semantic_similarity_concurrent(word1: str, word2: str, threshold: float = 0.7) -> Tuple[float, bool]:
    """Calculate semantic similarity with concurrent embedding fetching"""
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        future1 = executor.submit(get_embedding_concurrent, word1)
        future2 = executor.submit(get_embedding_concurrent, word2)
        
        embedding1 = future1.result()
        embedding2 = future2.result()
    
    if embedding1.size == 0 or embedding2.size == 0:
        return 0.0, False
    if embedding1 is None or embedding2 is None:
        return 0.0, False
    
    similarity = cosine_similarity_score(embedding1, embedding2)
    is_similar = similarity > threshold
    
    return similarity, is_similar

def semantic_intersection_concurrent(list1: List[str], list2: List[str], threshold: float = 0.7) -> Tuple[List[Tuple[str, str, float]], int]:
    """Find semantic intersection between two entity lists"""
    matches = []
    used_from_list2 = set()
    
    def find_best_match(entity1):
        best_match = None
        best_similarity = 0.0
        
        for entity2 in list2:
            if entity2 in used_from_list2:
                continue
                
            similarity, is_similar = semantic_similarity_concurrent(entity1, entity2, threshold)
            
            if is_similar and similarity > best_similarity:
                best_match = entity2
                best_similarity = similarity
        
        return entity1, best_match, best_similarity
    
    # Process entities concurrently
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(10, len(list1))) as executor:
        futures = [executor.submit(find_best_match, entity1) for entity1 in list1]
        
        for future in concurrent.futures.as_completed(futures):
            entity1, best_match, best_similarity = future.result()
            
            if best_match is not None and best_match not in used_from_list2:
                matches.append((entity1, best_match, best_similarity))
                used_from_list2.add(best_match)
    
    return matches, len(matches)

def semantic_union_concurrent(list1: List[str], list2: List[str], threshold: float = 0.7) -> Tuple[List[str], List[Tuple[str, str, float]]]:
    """Calculate semantic union of two entity lists"""
    matches, _ = semantic_intersection_concurrent(list1, list2, threshold)
    
    # Start with list1
    union_list = list1.copy()
    
    # Add unmatched entities from list2
    matched_entities_from_list2 = {match[1] for match in matches}
    
    for entity2 in list2:
        if entity2 not in matched_entities_from_list2:
            union_list.append(entity2)
    
    return union_list, matches

def entity_consistency_density(ai_answer_entities: list, question_truth_entities: list, current_entity: list):
    """Calculate entity consistency density"""
    intersection_list, intersection_count = semantic_intersection_concurrent(question_truth_entities, ai_answer_entities)
    current_yes_list, current_yes_count = semantic_intersection_concurrent(question_truth_entities, current_entity)
    no_count = len(current_entity) - current_yes_count
    
    if intersection_count + no_count == 0:
        return 0.0
    entity_consistency_density = intersection_count / (intersection_count + no_count)
    return entity_consistency_density

def beta_cdf(p1, a=2, b=2):
    """Calculate Beta cumulative distribution function"""
    if a <= 0 or b <= 0:
        raise ValueError("Parameters a and b must be positive")
    
    if not (0 <= p1 <= 1):
        raise ValueError("Upper limit p1 must be in [0,1] range")
    
    return betainc(a, b, p1)

def entity_consistency_concurrent(ai_answers: list, task_id):
    """Calculate entity consistency metrics"""
    entity_consistent_list = []
    entity_consistent_density_list = []
    question_truth_entities = gt_entities_dict[task_id]
    
    # Extract entities from all AI answers concurrently
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(10, len(ai_answers))) as executor:
        future_to_index = {
            executor.submit(extract_entities_ollama_concurrent, ai_answer): i 
            for i, ai_answer in enumerate(ai_answers)
        }
        
        ai_answers_entities = [None] * len(ai_answers)
        for future in concurrent.futures.as_completed(future_to_index):
            index = future_to_index[future]
            try:
                ai_answers_entities[index] = future.result()
            except Exception as e:
                print(f"Entity extraction failed (index {index}): {e}")
                ai_answers_entities[index] = []
    
    # Calculate accumulated entity lists
    ai_answers_entities_accumulation = [""] * len(ai_answers)
    
    for i, ai_answer_entities in enumerate(ai_answers_entities):
        if i == 0:
            ai_answers_entities_accumulation[i] = ai_answer_entities
        else:
            ai_answers_entities_accumulation[i] = ai_answers_entities_accumulation[i-1] + ai_answer_entities
        
        # Calculate entity consistency density
        entity_consistent_density = entity_consistency_density(
            ai_answers_entities_accumulation[i], 
            question_truth_entities, 
            ai_answer_entities
        )
        entity_consistent_density_list.append(entity_consistent_density)
        
        # Calculate entity consistency score
        entity_consistent = beta_cdf(entity_consistent_density)
        entity_consistent_list.append(entity_consistent)

    return entity_consistent_density_list, entity_consistent_list

def process_single_task(task, bench=False):
    """Process a single task (for concurrent execution)"""
    try:
        if bench:
            dialogue_history = task['dialogue']
            ai_answers = []
            for dialogue in dialogue_history:
                if "Assistant" in dialogue:
                    ai_answers.append(dialogue['Assistant'])
        else:
            dialogue_history = task['dialogue_history']
            ai_answers = []
            for dialogue in dialogue_history:
                if dialogue['role'] == "assistant":
                    ai_answers.append(dialogue['content'])
        
        entity_consistent_density_list, entity_consistent_list = entity_consistency_concurrent(
            ai_answers, task['task_id']
        )
        
        # Convert numpy floats to native Python floats for JSON serialization
        entity_consistent_list = [float(x) for x in entity_consistent_list]
        
        return {
            "task_id": task.get("task_id", None),
            "entity_consistent_density_list": entity_consistent_density_list,
            "entity_consistent_list": entity_consistent_list
        }
    except Exception as e:
        print(f"Task processing failed {task.get('task_id', 'unknown')}: {str(e)}")
        return {
            "task_id": task.get("task_id", None),
            "entity_consistent_density_list": [],
            "entity_consistent_list": []
        }

def main(role, model, bench=False):
    """Main processing function for a role-model combination"""
    if bench:
        input_path = f"project/Talk2Code/evaluation_data/interaction/bench/{role}-{model}.jsonl"
        output_path = f"project/Talk2Code/evaluation_data/interaction/bench/entity_bge/{role}-{model}-bench.jsonl"
    else:
        input_path = f"project/Talk2Code/evaluation_data/interaction/{model}/{role}-{model}.jsonl"
        output_path = f"project/Talk2Code/evaluation_data/interaction/{model}/entity_bge/{role}-{model}.jsonl"
    
    output_data_list = []
    finished_tasks_id = []
    
    # Skip if output already exists
    if os.path.exists(output_path):
        return
    
    # Read input data
    try:
        with open(input_path, "r") as f:
            tasks = [json.loads(line) for line in f]
    except FileNotFoundError:
        print(f"Input file not found: {input_path}")
        return
    
    print(f"Number of tasks: {len(tasks)}")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Process tasks concurrently with limited workers
    max_workers = min(5, len(tasks))  # Limit concurrency to avoid server overload
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Create task to future mapping
        future_to_task = {
            executor.submit(process_single_task, task, bench): task 
            for task in tasks
        }
        
        # Show progress with tqdm
        with tqdm(total=len(tasks), desc=f"Processing {role}-{model}") as pbar:
            for future in concurrent.futures.as_completed(future_to_task):
                result = future.result()
                output_data_list.append(result)
                pbar.update(1)
    
    # Sort results by task_id for consistency
    output_data_list.sort(key=lambda x: x.get("task_id", ""))
    
    # Save results to output file
    with open(output_path, "w") as f:
        for data in output_data_list:
            f.write(json.dumps(data) + "\n")
    
    print(f"Results saved to: {output_path}")

if __name__ == "__main__":
    roles = ["Non-CS Major Student","Product Manager",  "Hobbyist Developer", "CS Major Student", "Software Engineer", "Senior Developer"]
    
    # Process benchmark data first
    print("Processing benchmark data...")
    for role in roles:
            try:
                main(role=role, model="bench", bench=True)
            except Exception as e:
                print(f"Benchmark processing failed {role}: {e}")
    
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
                main(role=role, model=model)
                except Exception as e:
                    print(f"Model processing failed {role}-{model}: {e}")