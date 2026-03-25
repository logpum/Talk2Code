import requests
from tqdm import tqdm
import json
import sys
import os
import concurrent.futures
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import extract_python_function
from openai import OpenAI

# Use your vLLM to run LLM and set the URL
client = OpenAI(
    base_url="",
    api_key="",
)

def llm_generate(prompt):
    completion = client.chat.completions.create(
        extra_body={},
        model="llama3.3:70b",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": prompt
            }
        ]
    )
    return completion.choices[0].message.content

def process_task(dialogue, tasks_by_id, evaluate_prompt):
    try:
        task_id = dialogue['task_id']
        dia = dialogue['dialogue']
        prompt = evaluate_prompt + json.dumps(dia, indent=4, ensure_ascii=False)
        response = llm_generate(prompt)
        task_to_write = tasks_by_id[task_id]
        if "</think>" in response:
            task_to_write["thinking"] = response
            response = response.split("</think>")[-1]
        response = response.replace("```python", "").replace("```", "")
        task_to_write["evaluate_answer"] = response
        code = extract_python_function(response)
        if code is None:
            code = response
        task_to_write["code"] = code
        return task_to_write
    except Exception as e:
        print(f"Error processing dialogue {task_id}: {e}")
        return None

def main(
    role="",
    data_path=None,
    save_path=None,
    model="",
    evaluate_prompt="/home/weibin/project/code_benchmark/prompt/evaluate_code_nojson.txt",
    num_tasks=10000,
    k=1,  # How many times each task has been repeated
    task_id=None,
    batch_size=1000,  # Control the number of concurrent threads
):
    if data_path is None:
        data_path = f"project/Talk2Code/benchmark/{role}.jsonl"
    if save_path is None:
        save_path = f"project/Talk2Code/evaluate_data/direct/{model}/{role}-{model}.jsonl"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with open(evaluate_prompt, "r") as fb:
        evaluate_prompt = fb.read()
    dialogues = []
    tasks_by_id = {}

    # Open and read the file
    with open(data_path, 'r', encoding='utf-8') as file:
        tasks = [json.loads(line) for line in file]
        num_tasks = min(num_tasks, len(tasks))
        tasks = tasks[:num_tasks]

    print(f"Processing {len(tasks)} tasks")
    for task in tasks:
        tasks_by_id[task['task_id']] = task
        try:
            if 'dialogue' in task and isinstance(task['dialogue'], list):
                dialogue = task['dialogue']
                if dialogue:
                    last_dict = dialogue[-1]
                    if 'Assistant' in last_dict:
                        del last_dict['Assistant']
                    if not last_dict:
                        dialogue.pop()
                dialogues.append({"task_id": task['task_id'], "dialogue": dialogue})
        except json.JSONDecodeError:
            continue

    # Process dialogues using multithreading
    with open(save_path, 'w', encoding='utf-8') as output_file:
        with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as executor:
            # Create future objects list
            futures = []
            for dialogue in dialogues:
                futures.append(
                    executor.submit(
                        process_task,
                        dialogue,
                        tasks_by_id,
                        evaluate_prompt
                    )
                )

            # Use tqdm to display progress
            for future in tqdm(
                concurrent.futures.as_completed(futures),
                total=len(futures),
                desc=f"Processing dialogues for {role}"
            ):
                result = future.result()
                if result:
                    output_file.write(json.dumps(result, ensure_ascii=False) + '\n')

if __name__ == "__main__":
    roles = ["Non-CS Major Student", "Product Manager", "Hobbyist Developer", 
             "CS Major Student", "Software Engineer", "Senior Developer"]
    models = ["llama3.3:70b"]
    for model in models:
        for r in roles:
            print(f"Processing {r} with {model}")
            main(role=r, model=model, batch_size=1000)