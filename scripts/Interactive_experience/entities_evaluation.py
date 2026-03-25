import re
import numpy as np
from collections import defaultdict, Counter
from scipy.spatial.distance import jensenshannon
import json
import os

class EntityConsistencyMetric:
    def __init__(self, ground_truth_description=None, ground_truth_solution=None):
        """
        Initialize the Entity Consistency Metric
        
        Args:
            ground_truth_description: Complete problem description
            ground_truth_solution: Standard solution code
        """
        self.ground_truth_description = ground_truth_description
        self.ground_truth_solution = ground_truth_solution
        self.nlp = None
        
        # Initialize spaCy model
        self._init_spacy()
        
        # Weights for code-related entities
        self.entity_weights = {
            'core_concept': 0.4,      # Core concepts: list, numbers, threshold etc.
            'function_name': 0.3,     # Function names: check_close_numbers etc.
            'algorithm': 0.2,         # Algorithm concepts: nested loops, absolute difference etc.
            'language_specific': 0.1  # Language specifics: Python, range, abs etc.
        }
        
        # Predefined code entity categories
        self.entity_categories = {
            'core_concept': ['list', 'numbers', 'threshold', 'value', 'array', 'elements', 'pair', 'distance'],
            'function_name': ['check_close_numbers', 'has_close_elements', 'function', 'method'],
            'algorithm': ['nested loops', 'absolute difference', 'iterate', 'compare', 'boolean', 'return'],
            'language_specific': ['python', 'range', 'abs', 'len', 'true', 'false', 'def']
        }
        
        # If ground truth is provided, extract entities as baseline
        self.ground_truth_entities = []
        if ground_truth_description:
            self.ground_truth_entities.extend(self.extract_entities(ground_truth_description))
        if ground_truth_solution:
            self.ground_truth_entities.extend(self.extract_entities(ground_truth_solution))
        
        # Deduplicate
        self.ground_truth_entities = list(set(self.ground_truth_entities))
        
        if self.ground_truth_entities:
            print(f"Ground truth entities: {self.ground_truth_entities}")
    
    def _init_spacy(self):
        """Initialize spaCy model"""
        try:
            import spacy
            self.nlp = spacy.load("en_core_web_sm")
            print("spaCy model initialized successfully")
        except ImportError:
            print("Please install spaCy: pip install spacy")
            print("Then download model: python -m spacy download en_core_web_sm")
            raise ImportError("spaCy not installed")
        except OSError:
            print("spaCy model not found, please run: python -m spacy download en_core_web_sm")
            raise OSError("spaCy model not found")
        except Exception as e:
            print(f"spaCy initialization failed: {e}")
            raise e
    
    def extract_entities(self, text):
        """Extract entities using spaCy"""
        if not self.nlp:
            raise RuntimeError("spaCy model not initialized")
        
        try:
            entities = []
            doc = self.nlp(text.lower())
            
            # 1. Extract named entities
            for ent in doc.ents:
                if ent.label_ in ['PERSON', 'ORG', 'PRODUCT', 'GPE', 'EVENT']:
                    entities.append(ent.text)
            
            # 2. Extract programming-related words
            programming_words = {
                'list', 'array', 'function', 'method', 'class', 'object',
                'variable', 'parameter', 'argument', 'return', 'value',
                'number', 'numbers', 'integer', 'float', 'string', 'boolean',
                'true', 'false', 'null', 'undefined', 'threshold', 'distance',
                'algorithm', 'loop', 'iteration', 'iterate', 'compare',
                'check', 'verify', 'validate', 'calculate', 'compute',
                'python', 'javascript', 'java', 'c++', 'rust', 'go',
                'numpy', 'pandas', 'scipy', 'matplotlib', 'sklearn',
                'enumerate', 'range', 'len', 'abs', 'min', 'max', 'sum',
                'def', 'class', 'import', 'from', 'if', 'else', 'elif',
                'for', 'while', 'try', 'except', 'finally', 'with', 'as'
            }
            
            for token in doc:
                if (token.text.lower() in programming_words and 
                    not token.is_stop and 
                    not token.is_punct and 
                    len(token.text) > 1):
                    entities.append(token.text.lower())
            
            # 3. Extract function name patterns
            func_patterns = [
                r'\b[a-zA-Z_][a-zA-Z0-9_]*\(\)',  # Function calls
                r'`[^`]+`',                        # Code snippets
                r'\bdef\s+[a-zA-Z_][a-zA-Z0-9_]*',  # Function definitions
            ]
            
            for pattern in func_patterns:
                matches = re.findall(pattern, text)
                entities.extend([match.strip('`') for match in matches])
            
            # 4. Extract multi-word concepts
            multi_word_concepts = [
                'nested loops', 'absolute difference', 'threshold value',
                'list of numbers', 'close numbers', 'boolean value',
                'function call', 'return statement', 'for loop', 'while loop',
                'if statement', 'machine learning', 'data science',
                'check_close_numbers', 'has_close_elements'
            ]
            
            text_lower = text.lower()
            for concept in multi_word_concepts:
                if concept in text_lower:
                    entities.append(concept)
            
            # 5. Use spaCy dependency parsing to extract compound concepts
            for chunk in doc.noun_chunks:
                chunk_text = chunk.text.lower()
                if (len(chunk_text.split()) <= 3 and 
                    any(word in chunk_text for word in programming_words)):
                    entities.append(chunk_text)
            
            # Clean and filter entities
            return self._clean_entities(entities)
            
        except Exception as e:
            print(f"spaCy entity extraction failed: {e}")
            raise e
    
    def _clean_entities(self, entities):
        """Clean and filter entities"""
        cleaned_entities = []
        
        # Define stop words
        stop_words = {
            'the', 'and', 'or', 'in', 'of', 'to', 'for', 'with', 'by', 'is', 'are', 'was', 'were',
            'a', 'an', 'this', 'that', 'these', 'those', 'i', 'you', 'we', 'they', 'it', 'he', 'she',
            'my', 'your', 'our', 'their', 'his', 'her', 'its', 'can', 'could', 'should', 'would',
            'will', 'shall', 'may', 'might', 'must', 'need', 'want', 'have', 'has', 'had', 'do', 'does',
            'did', 'get', 'got', 'go', 'going', 'come', 'coming', 'see', 'look', 'find', 'know',
            'think', 'believe', 'say', 'tell', 'ask', 'answer', 'help', 'try', 'use', 'make', 'take',
            'give', 'put', 'set', 'let', 'run', 'work', 'play', 'show', 'move', 'turn', 'start', 'stop',
            'end', 'begin', 'continue', 'finish', 'complete', 'done', 'ready', 'ok', 'good', 'bad',
            'big', 'small', 'long', 'short', 'high', 'low', 'fast', 'slow', 'easy', 'hard', 'simple',
            'complex', 'new', 'old', 'first', 'last', 'next', 'previous', 'same', 'different', 'other',
            'all', 'some', 'any', 'every', 'each', 'both', 'either', 'neither', 'no', 'not', 'only',
            'just', 'also', 'too', 'very', 'quite', 'rather', 'pretty', 'much', 'many', 'few', 'little',
            'more', 'less', 'most', 'least', 'best', 'worst', 'better', 'worse', 'here', 'there',
            'where', 'when', 'why', 'how', 'what', 'which', 'who', 'whom', 'whose', 'something',
            'anything', 'nothing', 'everything', 'someone', 'anyone', 'everyone', 'nobody', 'checking'
        }
        
        for entity in entities:
            if isinstance(entity, str):
                entity = entity.strip().lower().strip('- ')  # Remove list markers
                
                # More strict filtering conditions
                if (len(entity) > 1 and 
                    entity not in stop_words and
                    not entity.isdigit() and
                    len(entity) < 30 and  # Avoid too long "entities"
                    not entity.startswith(('http', 'www', 'ftp')) and  # Avoid URLs
                    not entity.startswith(('i ', 'you ', 'we ', 'they ')) and  # Avoid sentence fragments
                    not any(char in entity for char in ['(', ')', '[', ']', '{', '}', ':', '\n', '\\']) and  # Avoid code snippets
                    not entity.startswith(('the ', 'a ', 'an ')) and  # Avoid articles at start
                    not entity.endswith(('the', 'a', 'an')) and  # Avoid articles at end
                    len(entity.split()) <= 4):  # Limit word count
                    cleaned_entities.append(entity)
        
        return list(set(cleaned_entities))  # Deduplicate
    
    def categorize_entities(self, entities):
        """Categorize entities and assign weights"""
        categorized = defaultdict(list)
        
        for entity in entities:
            entity_lower = entity.lower().strip('`')
            found_category = False
            
            for category, keywords in self.entity_categories.items():
                if any(keyword in entity_lower for keyword in keywords):
                    categorized[category].append(entity_lower)
                    found_category = True
                    break
            
            if not found_category:
                categorized['other'].append(entity_lower)
        
        return categorized
    
    def calculate_weighted_distribution(self, entities):
        """Calculate weighted entity distribution"""
        categorized = self.categorize_entities(entities)
        weighted_counts = defaultdict(float)
        
        for category, entity_list in categorized.items():
            weight = self.entity_weights.get(category, 0.05)  # Other categories have lower weight
            entity_counter = Counter(entity_list)
            
            for entity, count in entity_counter.items():
                weighted_counts[entity] += count * weight
        
        # Normalize to probability distribution
        total = sum(weighted_counts.values())
        if total == 0:
            return {}
        
        return {entity: count/total for entity, count in weighted_counts.items()}
    
    def js_divergence(self, dist1, dist2):
        """Calculate Jensen-Shannon divergence"""
        if not dist1 or not dist2:
            return 1.0  # If one distribution is empty, return maximum divergence
        
        # Get union of all entities
        all_entities = set(dist1.keys()) | set(dist2.keys())
        
        # Build probability vectors
        p = np.array([dist1.get(entity, 0) for entity in all_entities])
        q = np.array([dist2.get(entity, 0) for entity in all_entities])
        
        # Avoid division by zero
        p = np.where(p == 0, 1e-10, p)
        q = np.where(q == 0, 1e-10, q)
        
        # Renormalize
        p = p / np.sum(p)
        q = q / np.sum(q)
        
        return jensenshannon(p, q)
    
    def categorize_dialogue_stages(self, dialogue_history):
        """Categorize dialogue into different stages"""
        stages = []
        current_stage = {'type': 'clarification', 'user_turns': [], 'system_turns': []}
        
        for i, turn in enumerate(dialogue_history):
            if turn['speaker'] == 'user':
                current_stage['user_turns'].append(turn['message'])
            else:
                current_stage['system_turns'].append(turn['message'])
                
                # Check if entering solution phase
                solution_keywords = [
                    'here\'s how', 'let\'s implement', 'here\'s the code', 
                    'def ', 'function', '```python', '```', 'implement',
                    'here\'s the implementation', 'let\'s write'
                ]
                
                if any(keyword in turn['message'].lower() for keyword in solution_keywords):
                    # If current stage is not empty, save it first
                    if current_stage['user_turns'] or current_stage['system_turns']:
                        stages.append(current_stage)
                    
                    # Start new solution stage
                    current_stage = {
                        'type': 'solution', 
                        'user_turns': [], 
                        'system_turns': [turn['message']]
                    }
                    continue
        
        # Add the last stage
        if current_stage['user_turns'] or current_stage['system_turns']:
            stages.append(current_stage)
        
        return stages
    
    def calculate_ground_truth_alignment(self, entities):
        """Calculate alignment with ground truth entities"""
        if not self.ground_truth_entities or not entities:
            return 0.0
        
        entity_set = set(entities)
        ground_truth_set = set(self.ground_truth_entities)
        
        # Calculate overlap
        overlap = len(entity_set & ground_truth_set)
        
        # Calculate precision and recall
        precision = overlap / len(entity_set) if entity_set else 0
        recall = overlap / len(ground_truth_set) if ground_truth_set else 0
        
        # F1 score
        f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return f1_score
    
    def calculate_solution_consistency(self, user_entities, system_entities):
        """Calculate consistency in solution phase"""
        if not system_entities:
            return 0.0
        
        # Base consistency: user entity coverage
        base_consistency = 0.0
        if user_entities:
            user_dist = self.calculate_weighted_distribution(user_entities)
            system_dist = self.calculate_weighted_distribution(system_entities)
            
            # Calculate user entity coverage in system entities
            user_core_entities = set(user_dist.keys())
            system_core_entities = set(system_dist.keys())
            
            # Core entity overlap
            core_overlap = len(user_core_entities & system_core_entities)
            core_coverage = core_overlap / len(user_core_entities) if user_core_entities else 0
            
            # Weighted entity coverage
            weighted_coverage = 0.0
            for entity, user_weight in user_dist.items():
                if entity in system_dist:
                    weighted_coverage += user_weight
            
            # Combined score: core coverage + weighted coverage
            base_consistency = (core_coverage * 0.4) + (weighted_coverage * 0.6)
        
        # If ground truth is available, calculate alignment
        if self.ground_truth_entities:
            ground_truth_alignment = self.calculate_ground_truth_alignment(system_entities)
            # Combine base consistency with ground truth alignment
            if user_entities:
                final_score = (base_consistency * 0.6) + (ground_truth_alignment * 0.4)
            else:
                # If no user entities, rely mainly on ground truth alignment
                final_score = ground_truth_alignment
        else:
            final_score = base_consistency
        
        return final_score
    
    def calculate_expansion_consistency(self, user_entities, system_entities):
        """Calculate expansion consistency in clarification phase"""
        user_dist = self.calculate_weighted_distribution(user_entities)
        system_dist = self.calculate_weighted_distribution(system_entities)
        
        if not user_dist:
            return 0.0
        
        # Calculate how many system entities are reasonable expansions of user entities
        user_core_entities = set(user_dist.keys())
        system_core_entities = set(system_dist.keys())
        
        # Calculate overlap
        overlap = len(user_core_entities & system_core_entities)
        user_total = len(user_core_entities)
        
        if user_total == 0:
            return 0.0
        
        # Base overlap score
        base_score = overlap / user_total
        
        # If ground truth is available, check if system expands in correct direction
        if self.ground_truth_entities:
            # Calculate alignment of new system entities with ground truth
            system_new_entities = system_core_entities - user_core_entities
            if system_new_entities:
                new_entities_alignment = self.calculate_ground_truth_alignment(list(system_new_entities))
                # If new entities align well with ground truth, reduce expansion penalty
                expansion_bonus = new_entities_alignment * 0.2
            else:
                expansion_bonus = 0.0
        else:
            expansion_bonus = 0.0
        
        # Expansion penalty calculation
        expansion_ratio = len(system_core_entities - user_core_entities) / max(len(user_core_entities), 1)
        expansion_penalty = min(expansion_ratio * 0.1, 0.3)  # Maximum penalty of 30%
        
        # Final score
        final_score = base_score + expansion_bonus - expansion_penalty
        
        return max(0, min(1, final_score))  # Ensure score is between 0-1
    
    def calculate_entity_consistency(self, dialogue_history):
        """Calculate overall entity consistency"""
        stages = self.categorize_dialogue_stages(dialogue_history)
        consistency_scores = []
        stage_weights = []
        
        # Collect all user entities as baseline
        all_user_entities = []
        for stage in stages:
            for turn in stage['user_turns']:
                all_user_entities.extend(self.extract_entities(turn))
        
        for i, stage in enumerate(stages):
            # Extract user and system entities
            user_entities = []
            system_entities = []
            
            for turn in stage['user_turns']:
                user_entities.extend(self.extract_entities(turn))
            
            for turn in stage['system_turns']:
                system_entities.extend(self.extract_entities(turn))
            
            # Handle consistency calculation for different stages
            if stage['type'] == 'clarification':
                # Clarification phase: user entities vs system entities
                if user_entities:
                    score = self.calculate_expansion_consistency(user_entities, system_entities)
                else:
                    score = 0.0
            else:  # solution stage
                # Solution phase: all user entities vs system entities
                if all_user_entities:
                    score = self.calculate_solution_consistency(all_user_entities, system_entities)
                else:
                    score = 0.0
            
            consistency_scores.append(score)
            # Set weights based on stage type
            if stage['type'] == 'clarification':
                weight = len(stage['user_turns']) + len(stage['system_turns'])
            else:  # solution stage
                weight = len(stage['system_turns']) * 1.5  # Solution phase has slightly higher weight
            stage_weights.append(weight)
        
        if not consistency_scores:
            return 0.0
            
        # Weighted average
        weighted_score = sum(score * weight for score, weight in zip(consistency_scores, stage_weights))
        total_weight = sum(stage_weights)
        
        return weighted_score / total_weight if total_weight > 0 else 0.0
    
    def detailed_analysis(self, dialogue_history):
        """Provide detailed analysis results"""
        stages = self.categorize_dialogue_stages(dialogue_history)
        results = {
            'overall_consistency': self.calculate_entity_consistency(dialogue_history),
            'stage_details': []
        }
        
        # Collect all user entities as baseline
        all_user_entities = []
        for stage in stages:
            for turn in stage['user_turns']:
                all_user_entities.extend(self.extract_entities(turn))
        
        for i, stage in enumerate(stages):
            user_entities = []
            system_entities = []
            
            for turn in stage['user_turns']:
                user_entities.extend(self.extract_entities(turn))
            
            for turn in stage['system_turns']:
                system_entities.extend(self.extract_entities(turn))
            
            user_dist = self.calculate_weighted_distribution(user_entities)
            system_dist = self.calculate_weighted_distribution(system_entities)
            
            if stage['type'] == 'clarification':
                consistency_score = self.calculate_expansion_consistency(user_entities, system_entities)
            else:
                # Solution phase: compare with all user entities from entire dialogue
                consistency_score = self.calculate_solution_consistency(all_user_entities, system_entities)
            
            stage_result = {
                'stage_type': stage['type'],
                'user_entities': user_entities,
                'system_entities': system_entities,
                'user_distribution': user_dist,
                'system_distribution': system_dist,
                'consistency_score': consistency_score,
                'user_turns_count': len(stage['user_turns']),
                'system_turns_count': len(stage['system_turns'])
            }
            
            # For solution phase, add comparison with global user entities
            if stage['type'] == 'solution':
                stage_result['reference_user_entities'] = all_user_entities
                stage_result['reference_user_distribution'] = self.calculate_weighted_distribution(all_user_entities)
                if self.ground_truth_entities:
                    stage_result['ground_truth_alignment'] = self.calculate_ground_truth_alignment(system_entities)
                    stage_result['ground_truth_entities'] = self.ground_truth_entities
            
            # For clarification phase with ground truth, also calculate alignment
            if stage['type'] == 'clarification' and self.ground_truth_entities:
                stage_result['ground_truth_alignment'] = self.calculate_ground_truth_alignment(system_entities)
            
            results['stage_details'].append(stage_result)
        
        return results

def get_formatted_dialogue(dialogue_history):
    dialogues = []
    for i, dia in enumerate(dialogue_history):
        dialogues.append({"speaker": dia['role'], "message": dia['content']})
    return dialogues

def main(role, model, folder_path="project/Talk2Code/evaluation_data/interaction"):
    input_path = f"project/Talk2Code/evaluation_data/interaction/{model}/{role}-{model}.jsonl"

    
    output_file = os.path.join(folder_path, model, "entity-consistency", f"{role}-{model}-entity-consistency.jsonl")

    if os.path.exists(output_file):
        print(f"Result file already exists: {output_file}")
        return
    
    os.makedirs(os.path.join(folder_path, model, "entity-consistency"), exist_ok=True)

    with open(input_path, "r") as f:
        tasks = [json.loads(line) for line in f]
    
    # Prepare result structure
    results = {
        "with_ground_truth": [],
        "without_ground_truth": []
    }
    
    for i, task in enumerate(tasks):
        print(f"Processing task {i+1}/{len(tasks)}")
        dialogue_history = get_formatted_dialogue(task['dialogue_history'])
        ground_truth_description = task['description']
        ground_truth_solution = task['ground_truth']
        
        # Evaluation with Ground Truth
        metric_with_gt = EntityConsistencyMetric(
            ground_truth_description=ground_truth_description,
            ground_truth_solution=ground_truth_solution
        )
        score_with_gt = metric_with_gt.calculate_entity_consistency(dialogue_history)
        detailed_with_gt = metric_with_gt.detailed_analysis(dialogue_history)
        
        # Evaluation without Ground Truth
        metric_no_gt = EntityConsistencyMetric()
        score_no_gt = metric_no_gt.calculate_entity_consistency(dialogue_history)
        detailed_no_gt = metric_no_gt.detailed_analysis(dialogue_history)
        
        # Save results
        task_result_with_gt = {
            "task_id": task.get("task_id", f"task_{i}"),
            "overall_consistency": score_with_gt,
            "detailed_analysis": detailed_with_gt
        }
        
        task_result_without_gt = {
            "task_id": task.get("task_id", f"task_{i}"),
            "overall_consistency": score_no_gt,
            "detailed_analysis": detailed_no_gt
        }
        
        results["with_ground_truth"].append(task_result_with_gt)
        results["without_ground_truth"].append(task_result_without_gt)
    
    
    with open(output_file, 'w', encoding='utf-8') as f:
        # Save results line by line
        for with_gt, without_gt in zip(results["with_ground_truth"], results["without_ground_truth"]):
            # Combine both results into one record
            combined_result = {
                "task_id": with_gt["task_id"],
                "with_ground_truth": with_gt,
                "without_ground_truth": without_gt
            }
            f.write(json.dumps(combined_result, ensure_ascii=False) + "\n")
    
    print(f"Evaluation results saved to: {output_file}")
    
    # Calculate and print summary statistics
    avg_with_gt = sum(item["overall_consistency"] for item in results["with_ground_truth"]) / len(results["with_ground_truth"]) if results["with_ground_truth"] else 0
    avg_without_gt = sum(item["overall_consistency"] for item in results["without_ground_truth"]) / len(results["without_ground_truth"]) if results["without_ground_truth"] else 0
    
    print("="*50)
    print(f"Summary Statistics (Total {len(tasks)} tasks):")
    print(f"Average consistency with Ground Truth: {avg_with_gt:.3f}")
    print(f"Average consistency without Ground Truth: {avg_without_gt:.3f}")
    print(f"Ground Truth improvement: {avg_with_gt - avg_without_gt:+.3f}")
    improvement_pct = ((avg_with_gt - avg_without_gt) / avg_without_gt) * 100 if avg_without_gt > 0 else 0
    print(f"Improvement percentage: {improvement_pct:+.1f}%")
    print("="*50)

# Example usage
if __name__ == "__main__":
    role = ["Non-CS Major Student","Product Manager",  "Hobbyist Developer", "CS Major Student", "Software Engineer", "Senior Developer"]
    models = ["gemma3:27b", "glm4:9b", "llama3.1:8b", "llama3.2:1b", "llama3.2:3b", "mistral:7b", "qwen2.5:0.5b", "qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:7b", "qwen2.5:14b", "qwen2.5:32b", "qwen3:8b", "qwen3:14b"]
    for r in role:
        for m in models:
            main(role=r, model=m)