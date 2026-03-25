import json
import concurrent.futures
from openai import OpenAI
from tqdm import tqdm
from json_repair import repair_json
import os


def get_formatted_dialogue(dialogue_history):
    dialogues = []
    for i, dia in enumerate(dialogue_history):
        dialogues.append({"turn": i+1, "speaker": dia['role'], "message": dia['content']})
    return dialogues


def process_single_task(task, prompt, client):
    """Function to process a single task"""
    dialogue = get_formatted_dialogue(task['dialogue_history'])
    messages = [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": f"Original Problem Description: {task['description']}\n\n"
                                                f"Correct Solution: {task['canonical_solution']}\n\n"
                                                f"Dialogue History: {dialogue}"}
    ]
    try:
        for i in range(2):
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=messages
            )
            evaluation_result = response.choices[0].message.content
            # print(evaluation_result)
            if "```python" in evaluation_result:
                evaluation_result = evaluation_result.split("```json")[1].split("```")[0]
            if "```" in evaluation_result:
                evaluation_result = evaluation_result.split("```")[1].split("```")[0]
            evaluation_result = repair_json(evaluation_result)
            evaluation_result = json.loads(evaluation_result)
            if "evaluation_scores" in evaluation_result:
                evaluation_scores = evaluation_result["evaluation_scores"]
                keys = evaluation_scores.keys()
                keys = list(keys)
                if len(keys) == 5:
                    break
        return {
            "task": task,
            "evaluation_result": evaluation_result,
            "status": "success"
        }
    except Exception as e:
        return {
            "task": task,
            "evaluation_result": f"Error: {str(e)}",
            "status": "error"
        }


def process_batch_concurrent(tasks, prompt, clients):
    """Process a batch of tasks concurrently using multi-threading"""
    with concurrent.futures.ThreadPoolExecutor() as executor:
        # Assign a client to each task (round-robin)
        jobs = [
            executor.submit(process_single_task, task, prompt, clients[i % len(clients)])
            for i, task in enumerate(tasks)
        ]
        
        # Collect results
        results = [job.result() for job in jobs]
    
    return results


def main(folder_path="project/Talk2Code/evaluation_data/interaction",
        role="", 
        model="",
        prompt_path="",
        num_tasks=1000,
        batch_size=100,
        num_clients=10,  # Number of concurrent clients
        output_path=None):
    
    file_path = f"{folder_path}/{model}/{role}-{model}.jsonl"
    output_path = f"{folder_path}/{model}/{role}-{model}-evaluation.jsonl"

    if os.path.exists(output_path):
        output_path = f"{folder_path}/{model}/{role}-{model}-evaluation.jsonl"
        with open(output_path, 'r', encoding='utf-8') as file:
            finished_tasks = [json.loads(line) for line in file]
            finished_tasks_ids = [task['task']['task_id'] for task in finished_tasks]
    
    # Load task data
    with open(file_path, 'r', encoding='utf-8') as file:
        tasks = [json.loads(line) for line in file]
        num_tasks = min(num_tasks, len(tasks))
        tasks = tasks[:num_tasks]
    if os.path.exists(output_path):
        tasks = [task for task in tasks if task['task_id'] not in finished_tasks_ids]
    
    if prompt_path == "":
        prompt_path = f"project/Talk2Code/prompt/interactive_evaluation_{role}.txt"
    
    # Load prompt
    with open(prompt_path, "r", encoding="utf-8") as f:
        prompt = f.read()
    
    # gpt-4o-api
    clients = [
        OpenAI(
                base_url="",
                api_key="",
        )
        for _ in range(min(num_clients, batch_size))
    ]
    
    print(f"Starting to process {len(tasks)} tasks, batch size: {batch_size}, concurrent clients: {len(clients)}")
    
    all_results = []
    
    # Process tasks in batches
    for i in tqdm(range(0, len(tasks), batch_size), desc="Processing batches"):
        current_batch = tasks[i:i + batch_size]
        
        # Process current batch concurrently
        batch_results = process_batch_concurrent(current_batch, prompt, clients)
        all_results.extend(batch_results)
        
        # Optional: Save intermediate results
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                for result in all_results:
                    f.write(json.dumps(result, ensure_ascii=False) + '\n')
    
    return all_results


if __name__ == "__main__":
    role = ["Non-CS Major Student","Product Manager",  "Hobbyist Developer", "CS Major Student", "Software Engineer", "Senior Developer"]
    models = ["deepseek-r1"]
    for r in role:
        for m in models:
            print(f"Processing {r} {m}")
            main(role=r, model=m)