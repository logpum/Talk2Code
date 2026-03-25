import requests
from tqdm import tqdm
import json
from json_repair import repair_json
import time
import concurrent.futures
import os

# Configure proxy settings
os.environ["NO_PROXY"] = "10.105.0.47,127.0.0.1,10.104.2.60"

# API endpoint configuration
OLLAMA_API_URL = "http://10.105.0.47:11434/api/generate"  # Replace with your Ollama API URL

def ollama_generate(prompt: str, model: str) -> str:
    """Generate response using Ollama API"""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False
    }
    try:
        response = requests.post(OLLAMA_API_URL, json=payload)
        response.raise_for_status()  # Raise exception for HTTP errors
        return response.json()['response']
    except requests.exceptions.RequestException as e:
        print(f"API request failed: {e}")
        return ""

def process_task(task: dict, test_case_conversion_prompt: str, model: str, save_path: str) -> bool:
    """Process a single task and save results"""
    try:
        task_id = task['task_id']
        code = task['code']
        description = task['description']
        canonical_solution = task['canonical_solution']
        test = task['test_case_gt']
        
        # Format the prompt with task details
        formatted_prompt = test_case_conversion_prompt.replace('{code programming description}', description)
        formatted_prompt = formatted_prompt.replace('{corresponding correct code program}', canonical_solution)
        formatted_prompt = formatted_prompt.replace('{test case}', str(test))
        formatted_prompt = formatted_prompt.replace('{code written by a student}', code)
        
        # Get LLM response and repair JSON if needed
        response_llm = ollama_generate(formatted_prompt, model)
        response_llm = repair_json(response_llm)
        
        # Prepare result for saving
        save_item = {
            "task_id": task_id,
            "description": description,
            "canonical_solution": canonical_solution,
            "test_case_gt": test,
            "code": code,
            "response_llm": response_llm
        }
        
        # Append result to output file
        with open(save_path, 'a', encoding='utf-8') as fout:
            fout.write(json.dumps(save_item, ensure_ascii=False) + '\n')
        return True
        
    except (Exception, KeyError) as e:
        print(f"Error processing task {task.get('task_id', 'unknown')}: {e}")
        return False

def main(
    role: str = "Curious Parent",
    evaluate_model: str = "Qwen3:32B",
    data_path: str = None,
    save_path: str = None,
    model: str = "qwen2.5:14b",
    test_case_conversion_prompt: str = "project/Talk2Code/prompt/test_case_conversion.txt",
    num_tasks: int = 10000,
    batch_size: int = 15  # Batch processing size for concurrent execution
):
    """Main function to process evaluation tasks"""
    # Set default paths if not provided
    if data_path is None:
        data_path = f"project/Talk2Code/data/evaluate_data/{evaluate_model}/{role}-{evaluate_model}.jsonl"
    if save_path is None:
        save_path = f"project/Talk2Code/data/evaluate_data/{evaluate_model}/{role}-{evaluate_model}-test_case.jsonl"

    # Load prompt template
    try:
        with open(test_case_conversion_prompt, "r") as fb:
            test_case_conversion_prompt_content = fb.read()
    except FileNotFoundError:
        print(f"Prompt file not found: {test_case_conversion_prompt}")
        return

    # Load tasks from input file
    try:
        with open(data_path, "r") as fb:
            tasks = [json.loads(line) for line in fb]
            num_tasks = min(num_tasks, len(tasks))
            tasks = tasks[:num_tasks]
    except FileNotFoundError:
        print(f"Input file not found: {data_path}")
        return

    print(f"Processing {len(tasks)} tasks for {role} using {evaluate_model}")

    # Process tasks concurrently with ThreadPoolExecutor
    with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as executor:
        # Create futures for all tasks
        futures = [
            executor.submit(
                process_task,
                task,
                test_case_conversion_prompt_content,
                model,
                save_path
            )
            for task in tasks
        ]
        
        # Track progress with tqdm
        for future in tqdm(
            concurrent.futures.as_completed(futures),
            total=len(futures),
            desc=f"Processing {role} tasks"
        ):
            # We don't need the result here, but this ensures exceptions are raised
            future.result()

    print(f"Processing completed for {role}. Results saved to {save_path}")

if __name__ == "__main__":
    # Configuration for evaluation runs
    evaluate_models = ["llama3.3:70b", "qwen3-235b-a22b", "deepseek-r1"]
    roles = [
        "Non-CS Major Student",
        "Product Manager",
        "Hobbyist Developer",
        "CS Major Student",
        "Software Engineer",
        "Senior Developer"
    ]

    # Run evaluation for all model and role combinations
    for model in evaluate_models:
        for role in roles:
            try:
                print(f"Starting evaluation for {role} with model {model}")
                main(role=role, evaluate_model=model, batch_size=15)
            except Exception as e:
                print(f"Error processing {role} with {model}: {e}")