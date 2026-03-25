import concurrent
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import random
import time

import openai
import torch
from datasets import load_dataset
from fire import Fire
from huggingface_hub import login
from openai import OpenAI
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from environments import (HumanInteractionEnv)
from tqdm import tqdm
from transformers import AutoTokenizer
import requests
os.environ["NO_PROXY"] = "10.105.0.47,127.0.0.1,localhost"

# you vllm url
vllm_API_URL = ""

def vllm_generate(prompt: str, model: str) -> str:
    payload = {
        "model": model,
        "messages": prompt,
        "stream": False,
        "think": False
    }
    resp = requests.post(vllm_API_URL, json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()["message"]["content"]

class VLLMAgent:
    def __init__(
        self, model_id, agent_prompt, vllm_base_url, temperature, max_workers=5
    ):
        super().__init__()
        
        # Store vllm model name (extract from path if needed)
        # Use model_id directly if it doesn't have path format, otherwise extract basename
        if "/" in model_id:
            self.model_id = os.path.basename(model_id)
        else:
            self.model_id = model_id
        self.agent_prompt = agent_prompt
        # Initialize OpenAI client for vllm
        self.client = OpenAI(
            base_url=f"{vllm_base_url}/v1",
            api_key="vllm",
            timeout=8000
        )
        # Store parameters
        self.temperature = temperature
        self.max_workers = max_workers
        # self.tokenizer = tokenizer

    def _generate_single_completion(self, prompt_with_index):
        prompt, index = prompt_with_index
        try:
            if "qwen3:" in self.model_id:
                response = vllm_generate(prompt, self.model_id)
            else:
                # Convert formatted prompt back to message format for vllm
                # print(self.client.base_url)
                response = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=prompt,
                    max_tokens=1024,
                    temperature=self.temperature,
                )
                response = response.choices[0].message.content
                print(response)
            if "</think>" in response:
                response = response.split("</think>")[-1]

            return index, response
        except Exception as e:
            print(f"Error generating completion for index {index}: {e}")
            return index, "Error generating completion"

    def get_action(self, str_dialogue_histories, use_tqdm=True):
        print(f"Length of str_dialogue_histories: {len(str_dialogue_histories)}")
        # currently this does not work for duplicate dialogue histories
        new_index2original_index = {}
        undone_str_dialogue_histories = []
        for i, str_dialogue_history in enumerate(str_dialogue_histories):
            if str_dialogue_history is not None:
                new_index2original_index[len(undone_str_dialogue_histories)] = i
                undone_str_dialogue_histories.append(str_dialogue_history)

        formatted_prompts = []
        for str_dialogue_history in undone_str_dialogue_histories:
            print("----------------------------------------")
            print(type(str_dialogue_history))
            print(str_dialogue_history)
            print("----------------------------------------")
            messages = [
                {"role": "system", "content": self.agent_prompt}
            ]
            messages.extend(str_dialogue_history)
            formatted_prompts.append(messages)
            
        if len(formatted_prompts) == 0:
            return [None for _ in range(len(str_dialogue_histories))], [
                None for _ in range(len(str_dialogue_histories))
            ]
            
        prompts_with_indices = [(prompt, i) for i, prompt in enumerate(formatted_prompts)]
        outputs = [None] * len(formatted_prompts)
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_index = {
                executor.submit(self._generate_single_completion, prompt_with_index): prompt_with_index[1] 
                for prompt_with_index in prompts_with_indices
            }
            
            if use_tqdm:
                for future in tqdm(as_completed(future_to_index), total=len(future_to_index), desc="Generating completions"):
                    index, result = future.result()
                    outputs[index] = result
            else:
                for future in as_completed(future_to_index):
                    index, result = future.result()
                    outputs[index] = result

        real_formatted_prompts = [None for _ in range(len(str_dialogue_histories))]
        real_outputs = [None for _ in range(len(str_dialogue_histories))]
        for j, output in enumerate(outputs):
            real_outputs[new_index2original_index[j]] = output
            real_formatted_prompts[new_index2original_index[j]] = formatted_prompts[j]

        for i, output in enumerate(real_outputs):
            if output is None:
                assert (
                    str_dialogue_histories[i] is None
                ), f"{i} {str_dialogue_histories[i]} is not None"

        # import IPython; IPython.embed(); exit(1)
        return real_formatted_prompts, real_outputs