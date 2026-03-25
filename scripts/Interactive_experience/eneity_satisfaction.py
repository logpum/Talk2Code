import math
import json
import os

def calculate_entity_satisfaction(tasks):
    """
    Calculate entity satisfaction scores
    """
    sum_score = 0
    count = 0
    results = []
    
    for task in tasks:
        if "entity_consistent_density_list" not in task:
            continue
        
        entity_consistent_density_list = task["entity_consistent_density_list"]
        if len(entity_consistent_density_list) < 3:
            continue
        
        count += 1
        end_start = (entity_consistent_density_list[-2] - entity_consistent_density_list[0]) / (len(entity_consistent_density_list) - 1)
        
        if end_start < 0:
            end_start = - ((1 / (entity_consistent_density_list[-2] - entity_consistent_density_list[0])) * end_start) ** 2
        
        I = 0
        for i in range(1, len(entity_consistent_density_list) - 1):
            if entity_consistent_density_list[i] - entity_consistent_density_list[i-1] >= 0:
                I += 1
        
        I /= (len(entity_consistent_density_list) - 1)
        
        if I == 0:
            for i in range(1, len(entity_consistent_density_list) - 1):
                if entity_consistent_density_list[i] - entity_consistent_density_list[i-1] < 0:
                    I += 1
            I /= (len(entity_consistent_density_list) - 1)
        
        score = I * end_start
        sum_score += score
        results.append({
            "entity_consistent_density_list": entity_consistent_density_list,
            "score": score,
            "I": I,
            "end_start": end_start
        })
    
    avg_score = sum_score / count if count > 0 else 0
    return avg_score, results

def process_file(role, model):
    """
    Process a single file and return results
    """
    if model == "bench":
        file = f"project/Talk2Code/evaluation_data/interaction/{model}/{role}-{model}.jsonl"
        model_name = "bench"
    else:
        file = f"project/Talk2Code/evaluation_data/interaction/{model}/{role}-{model}.jsonl"
        model_name = model
    
    if not os.path.exists(file):
        return None
    
    with open(file, "r") as f:
        tasks = [json.loads(line) for line in f]
    
    avg_score, detailed_results = calculate_entity_satisfaction(tasks)
    
    return {
        "role": role,
        "model": model_name,
        "average_score": avg_score,
        "count": len(detailed_results)
    }

def save_results(results, output_file):
    """
    Save results to a JSONL file
    """
    with open(output_file, "w") as f:
        for result in results:
            if result is not None:  # Only save valid results
                f.write(json.dumps(result) + "\n")

if __name__ == "__main__":
    roles = ["Non-CS Major Student","Product Manager",  "Hobbyist Developer", "CS Major Student", "Software Engineer", "Senior Developer"]
    models = [
        "bench", "deepseek-v3", "glm4:9b", "llama3.1:8b", "llama3.2:3b", 
        "mistral:7b", "qwen2.5:1.5b", "qwen2.5:32b", "qwen2.5:7b", "qwen3:14b", 
        "deepseek-r1", "gemma3:27b", "gpt-4o", "llama3.2:1b", "llama3.3:70b", 
        "qwen2.5:0.5b", "qwen2.5:14b", "qwen2.5:3b", "qwen3-235b-a22b", "qwen3:8b"
    ]
    
    all_results = []
    
    for role in roles:
        for model in models:
                try:
                    result = process_file(role, model)
                    if result is not None:
                        all_results.append(result)
                        print(f"Processed: {role}-{model}")
                except Exception as e:
                    print(f"Failed to process {role}-{model}: {e}")
    
    # Save results to file
    output_file = "project/Talk2Code/results/entity_satisfaction_results.jsonl"
    save_results(all_results, output_file)
    print(f"All results saved to: {output_file}")