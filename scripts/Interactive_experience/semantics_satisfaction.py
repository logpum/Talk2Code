import math
import json
import os

def calculate_satisfaction(role="", model=""):
    """
    Calculate entity satisfaction score and return results
    """
    if model == "bench":
        file = f"project/Talk2Code/evaluation_data/interaction/bench/{role}-{model}.jsonl"
        model_name = "bench"
    else:
        file = f"project/Talk2Code/evaluation_data/interaction/{model}/{role}-{model}.jsonl"
        model_name = model
    
    if not os.path.exists(file):
        return None
    
    with open(file, "r") as f:
        tasks = [json.loads(line) for line in f]
    
    sum_score = 0
    valid_count = 0
    for task in tasks:
        if "similarities" not in task:
            continue
        
        similarities = task["similarities"]
        if len(similarities) < 3:
            continue
        
        valid_count += 1
        end_start = (similarities[-2] - similarities[0]) / (len(similarities) - 1)
        if end_start < 0:
            end_start = - ((1 / (similarities[-2] - similarities[0])) * end_start) ** 2
        
        # Calculate I (improvement score)
        I = 0
        for i in range(1, len(similarities) - 1):
            if similarities[i] - similarities[i-1] >= 0:
                I += 1
        
        I /= (len(similarities) - 1)
        
        # Handle case when I is 0 (all decreasing)
        if I == 0:
            for i in range(1, len(similarities) - 1):
                if similarities[i] - similarities[i-1] < 0:
                    I += 1
            I /= (len(similarities) - 1)
        
        sum_score += I * end_start
    
    if valid_count == 0:
        return None
    
    return sum_score / valid_count

def save_results_to_json(results, filename="semantic_satisfaction_results.json"):
    """Save results to a JSON file"""
    with open(filename, "w") as f:
        json.dump(results, f, indent=4)
    print(f"Results saved to {filename}")

def main():
    # Initialize results structure with roles as outer layer and models as inner layer
    results = {}
    
    roles = ["Non-CS Major Student","Product Manager",  "Hobbyist Developer", "CS Major Student", "Software Engineer", "Senior Developer"]
    models = [
        "bench",  # Include benchmark as one of the models
        "deepseek-v3", "glm4:9b", "llama3.1:8b", "llama3.2:3b", "mistral:7b",
        "qwen2.5:1.5b", "qwen2.5:32b", "qwen2.5:7b", "qwen3:14b", "deepseek-r1",
        "gemma3:27b", "gpt-4o", "llama3.2:1b", "llama3.3:70b", "qwen2.5:0.5b",
        "qwen2.5:14b", "qwen2.5:3b", "qwen3-235b-a22b", "qwen3:8b"
    ]
    
    # Initialize results data structure
    for role in roles:
        results[role] = {}
        for model in models:
            results[role][model] = {}
    
    print("Processing benchmark data...")
    for role in roles:
        try:
            satisfaction = calculate_satisfaction(role=role, model="bench")
            if satisfaction is not None:
                results[role]["bench"] = satisfaction
                print(f"{role}-bench: {satisfaction}")
        except Exception as e:
            print(f"Failed to process benchmark {role}: {e}")
    
    print("Processing model data...")
    for role in roles:
        for model in models[1:]:  # Skip first "bench" as it's already processed
            try:
                satisfaction = calculate_satisfaction(role=role, model=model)
                if satisfaction is not None:
                    results[role][model] = satisfaction
                    print(f"{role}-{model}: {satisfaction}")
            except Exception as e:
                print(f"Failed to process model {role}-{model}: {e}")
    
    save_results_to_json(results)
    print("Semantic satisfaction calculation completed")

if __name__ == "__main__":
    main()