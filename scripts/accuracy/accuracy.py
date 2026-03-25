import json
import sys
import os
import pandas as pd
from datetime import datetime
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import code_evaluate

def read_llm_test_case_responses(filepath):
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                data.append(obj)
            except json.JSONDecodeError as e:
                print(f"JSON parsing error: {e}\nContent: {line}")
    return data

def main(
    role = "Curious Parent",
    model = "Qwen2.5:14B",
):
    filepath = f"project/Talk2Code/evaluation_data/interaction/{model}/{role}-{model}-test_case.jsonl"
    
    try:
        responses = read_llm_test_case_responses(filepath)
        Average_correctness, Percentage_of_correct_trajectories, all_correctness, answering_situation = code_evaluate(responses)
        print(all_correctness)
        print("--------------------------------\n\n")
        
        return {
            'role': role,
            'model': model,
            'average_correctness': Average_correctness,
            'Percentage of correct trajectories': Percentage_of_correct_trajectories,
            'timestamp': datetime.now().isoformat(),
            'answering_situation': answering_situation
        }
    except FileNotFoundError:
        print(f"File not found: {filepath}")
        return None
    except Exception as e:
        print(f"Error processing {role}-{model}: {e}")
        return None

# Example usage
if __name__ == "__main__":
    roles = ["Non-CS Major Student","Product Manager", "Hobbyist Developer", "CS Major Student", "Software Engineer", "Senior Developer"]
    models = [
        "deepseek-r1"
    ]

    existing_combinations = set()
    result_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "accuracy_results","evaluation_results.json")
    if os.path.exists(result_path):
        try:
            with open(result_path, 'r', encoding='utf-8') as f:
                existing_results = json.load(f)
                for item in existing_results:
                    combination = (item.get('role'), item.get('model'))
                    existing_combinations.add(combination)
            print(f"Loaded {len(existing_combinations)} existing combinations")
        except Exception as e:
            print(f"Error reading existing results file: {e}")
            existing_combinations = set()
    
    print(existing_combinations)
    all_results = []
    
    for r in roles:
        for m in models:
            # Check if this combination has been processed
            if (r, m) in existing_combinations:
                print(f"Skipping already processed combination: {r}-{m}")
                continue
                
            result = main(role=r, model=m)
            if result is not None:
                all_results.append(result)
    
    if all_results:
        if os.path.exists(result_path):
            try:
                with open(result_path, 'r', encoding='utf-8') as f:
                    existing_results = json.load(f)
                all_results = existing_results + all_results
            except Exception as e:
                print(f"Error merging results: {e}")
        
        with open(result_path, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        print(f"Results saved to: {result_path}")
    
        df = pd.DataFrame(all_results)
        output_filename = f"evaluation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        df.to_csv(output_filename, index=False, encoding='utf-8')
        print(f"Results also saved as CSV: {output_filename}")

        json_filename = f"evaluation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        print(f"Results also saved as JSON: {json_filename}")
        
        print(f"\nTotal processed configurations: {len(all_results)}")
    else:
        print("No configurations were successfully processed")