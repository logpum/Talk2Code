import openai
import requests
import time
import random
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry

HUMAN_RESPONSE_CHARACTER_LIMIT = 400


class HumanInteractionEnvAPI:
    def __init__(self, headers, human_prompt, model_id, env_id=0, max_steps: int = 10):
        super().__init__()
        self.headers = headers
        self.human_prompt = human_prompt
        self.env_id = env_id

        self.model_id = model_id
        self.max_steps = max_steps
        self.problem_description = ""
        self.hidden_information = ""
        self.steps = 0
        self.dialogue_history = []
        self.done = False
        
        self.session = self._create_session_with_retries()

    def _create_session_with_retries(self):
        """创建带重试机制的requests session"""
        session = requests.Session()
        
        try:
            retry_strategy = Retry(
                total=3,
                backoff_factor=1,
                status_forcelist=[429, 500, 502, 503, 504],
                allowed_methods=["HEAD", "GET", "POST", "PUT", "DELETE", "OPTIONS", "TRACE"]
            )
        except TypeError:
            retry_strategy = Retry(
                total=3,
                backoff_factor=1,
                status_forcelist=[429, 500, 502, 503, 504],
                method_whitelist=["HEAD", "GET", "POST", "PUT", "DELETE", "OPTIONS", "TRACE"]
            )
        
        adapter = HTTPAdapter(max_retries=retry_strategy)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        return session

    def get_dialogue_history(self):
        messages = [
            {
                "role": d["role"],
                "content": d["content"],
            }
            for d in self.dialogue_history
        ]
        return messages

    def str_dialogue_history(self):
        result = ""
        for d in self.dialogue_history:
            result += str(d["role"]) + ":"
            result += str(d["content"]) + "\n\n\n\n"
        return result + "agent:"

    def reset(self, problem_description, hidden_information):
        self.problem_description = str(problem_description)
        self.hidden_information = str(hidden_information)
        self.answer = "No answer"
        self.steps = 0
        self.done = False
        self.dialogue_history = []
        self.dialogue_history.append(
            {
                "role": "user",
                "content": problem_description,
            }
        )
        return self.get_dialogue_history()

    def invoke_model(self):
        max_retries = 3
        base_delay = 0.5
        
        for attempt in range(max_retries):
            try:
                if attempt > 0:
                    delay = base_delay * (2 ** attempt) + random.uniform(0, 1)
                    print(f"Retry {attempt}, waiting {delay:.2f} seconds...")
                    time.sleep(delay)
                else:
                    time.sleep(random.uniform(0.1, 0.3))
                
                messages = [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {
                        "role": "user",
                        "content": self.human_prompt.format(
                            problem_description=self.problem_description,
                            hidden_information=self.hidden_information,
                            dialogue_history=self.str_dialogue_history(),
                        ),
                    },
                ]
                
                response = self.session.post(
                    'https://openrouter.ai/api/v1/chat/completions', 
                    headers=self.headers, 
                    json={
                        'model': self.model_id,
                        'messages': messages,
                        'provider': {
                            'only': ['crusoe']
                        }
                    },
                    timeout=30
                )
                
                if response.status_code == 429:
                    print(f"Rate limited, attempt {attempt + 1}")
                    if attempt < max_retries - 1:
                        time.sleep(2 ** (attempt + 1))
                        continue
                    else:
                        return "Rate limited. Please try again later."
                
                response.raise_for_status()
                
                result = response.json()
                return result['choices'][0]['message']['content']
                
            except requests.exceptions.SSLError as e:
                print(f"SSL Error on attempt {attempt + 1}: {e}")
                if attempt < max_retries - 1:
                    continue
                else:
                    print("Max SSL retries exceeded")
                    return "SSL connection failed. Please try again later."
                    
            except requests.exceptions.ConnectionError as e:
                print(f"Connection Error on attempt {attempt + 1}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** (attempt + 1))
                    continue
                else:
                    print("Max connection retries exceeded")
                    return "Connection failed. Please try again later."
                    
            except requests.exceptions.Timeout as e:
                print(f"Timeout Error on attempt {attempt + 1}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** (attempt + 1))
                    continue
                else:
                    print("Max timeout retries exceeded")
                    return "Request timed out. Please try again later."
                    
            except requests.exceptions.RequestException as e:
                print(f"Request Error on attempt {attempt + 1}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** (attempt + 1))
                    continue
                else:
                    print("Max request retries exceeded")
                    return "Request failed. Please try again later."
                    
            except KeyError as e:
                print(f"Response parsing error: {e}")
                print(f"Response content: {response.text if 'response' in locals() else 'No response'}")
                return "Invalid response format."
                
            except Exception as e:
                print(f"Unexpected error on attempt {attempt + 1}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** (attempt + 1))
                    continue
                else:
                    print("Max unexpected error retries exceeded")
                    return "Unexpected error occurred. Please try again later."
                
        return "Failed after all retries."

    def step(self, response, formatted_prompt=None):
        self.steps += 1
        if self.done:
            return None, 0, True

        raw_response = response

        if "OUTPUT:" in response:
            response = response.split("OUTPUT:")[1]
            # remove additional OUTPUT: if exists
            raw_response = "OUTPUT:".join(raw_response.split("OUTPUT:")[:2])

        if "I WANT TO ANSWER:" in response or self.steps >= self.max_steps:
            self.done = True
            if "I WANT TO ANSWER:" in response:
                self.answer = response.split("I WANT TO ANSWER:")[1]
            else:
                self.answer = response

        self.dialogue_history.append(
            {
                "role": "assistant",
                "content": response,
                "input": formatted_prompt,
                "output": raw_response,
            }
        )

        if not self.done:
            answer = self.invoke_model()
            self.dialogue_history.append(
                {"role": "user", "content": answer[:HUMAN_RESPONSE_CHARACTER_LIMIT]}
            )
        return self.get_dialogue_history() if not self.done else None, 0, self.done