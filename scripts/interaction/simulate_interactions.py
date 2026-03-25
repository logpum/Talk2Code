import concurrent
import json
import requests
import openai
from datasets import load_dataset
from fire import Fire
from huggingface_hub import login
from openai import OpenAI
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from environments import HumanInteractionEnv
from models.vllm_agent import VLLMAgent
from utils import extract_python_function
from tqdm import tqdm
from transformers import AutoTokenizer
import torch


def batch_interact_environment(agent, environments, tasks):
    with concurrent.futures.ThreadPoolExecutor() as executor:
        jobs = [
            executor.submit(
                env.reset, task["user_ask"], task["ground_truth"]
            )
            for env, task in zip(environments, tasks)
        ]
        batch_obs = [job.result() for job in jobs]
    for j in range(environments[0].max_steps + 1):  # just to be safe
        formatted_prompts, responses = agent.get_action(batch_obs)

        assert len(formatted_prompts) == len(responses)
        assert len(formatted_prompts) == len(environments)
        with concurrent.futures.ThreadPoolExecutor() as executor:
            jobs = [
                executor.submit(env.step, response, formatted_prompt)
                for env, response, formatted_prompt in zip(
                    environments, responses, formatted_prompts
                )
            ]
            batch_obs = [job.result()[0] for job in jobs]
    for task, env in zip(tasks, environments):
        task["evaluate_answer"] = env.answer
        task["dialogue_history"] = env.dialogue_history
        if "```python" in env.answer:
            env.answer = env.answer.split("```python")[1].split("```")[0]
        if "```" in env.answer:
            env.answer = env.answer.split("```")[1].split("```")[0]
        task["code"] = extract_python_function(env.answer)
        if task["code"] is None:
            task["code"] = env.answer
    return tasks


def main(
    hostname="localhost",
    input_path="",  # path of the environment files
    output_path="",
    user_prompt_path="project/Talk2Code/prompts/human_simulator_prompt.txt",
    agent_prompt_path="project/Talk2Code/prompts/llm_agent_code_prompt.txt",
    env_model="llama3",  # vllm model name for environment
    agent_model="llama3",  # vllm model name for agent
    batch_size=15,  # parallel size for the environment
    num_tasks=1000,
    max_steps=10,
    best_of_n=1,  # n sampling per task
    train=False,
    task_type="code",  # code or html
    port=8000,  # port for environment servers
    temperature=1.0,
    temp_path="",
    to_continue=False,
    vllm_base_url="",  # vllm API endpoint
): 

    with open(user_prompt_path, "r") as fb:
        human_prompt = fb.read()
    with open(agent_prompt_path, "r") as fb:
        agent_prompt = fb.read()

    with open(input_path, "r") as fb:
        tasks = [json.loads(line) for line in fb]
        tasks = tasks[:num_tasks]

    print(f"********************Number of tasks: {len(tasks)}**************")
    
    # Use vllm API for the environment
    print(f"Using vllm for environment model: {env_model}")
    # Extract model name for vllm (last part of the path)
    vllm_model_name = os.path.basename(env_model)
    clients = [
        OpenAI(base_url=f"{vllm_base_url}/v1", api_key="vllm",
            timeout=800)
        for _ in range(min(len(tasks) * best_of_n, batch_size))
    ]
    # Store the actual model name to be used with vllm
    env_model = vllm_model_name

    print("Creating environments")
    if task_type == "code":
        environments = [
            HumanInteractionEnv(
                client=client,
                human_prompt=human_prompt,
                model_id=env_model,
                env_id=i,
                max_steps=max_steps,
            )
            for i, client in enumerate(clients)
        ]
    else:
        raise NotImplementedError
    agent = VLLMAgent(
        model_id=agent_model,
        agent_prompt=agent_prompt,
        # tokenizer=tokenizer,
        vllm_base_url=vllm_base_url,
        temperature=temperature,
    )

    trajectory = []
    # for _ in range(best_of_n):
    tasks = tasks * best_of_n
    print(f"Number of tasks: {len(tasks)}")
    if to_continue and output_path is not None:
        print(
            "====================================Continuing from previous trajectory===================================="
        )
        with open(output_path, "r") as fb:
            trajectory = [json.loads(line) for line in fb]
    for i in tqdm(range(len(trajectory), len(tasks), batch_size)):
        current_tasks = tasks[i : i + batch_size]
        # if not isinstance(agent, VLLMAgent):
        trajectory.extend(
            batch_interact_environment(
                agent, environments[: len(current_tasks)], current_tasks
            )
        )
        with open(output_path, "w") as fb:
            for d in trajectory:
                fb.write(json.dumps(d) + "\n")


if __name__ == "__main__":
    role = ["Non-CS Major Student","Product Manager",  "Hobbyist Developer", "CS Major Student", "Software Engineer", "Senior Developer"]
    models = ["llama3.2:1b","llama3.2:3b", "llama3.1:8b", "mistral:7b", "glm4:9b"]
    for model in models:
        print(model)
        for r in roles:
            if not os.path.exists(f"project/Talk2Code/evaluation_data/interaction/{model}"):
                os.makedirs(f"project/Talk2Code/evaluation_data/interaction/{model}")
            input_file = f"project/Talk2Code/benchmark/{r}.jsonl"
            output_file = f"project/Talk2Code/evaluation_data/interaction/{model}/{r}-{model}.jsonl"
            Fire(main(
                input_path=input_file, 
                output_path=output_file, 
                agent_model=model,
                vllm_base_url="",
                env_model="llama3.3:70b"  # Specify the vllm model to use
            ))
    
