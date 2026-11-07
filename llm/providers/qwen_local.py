import requests


class QwenLocalProvider:
    def __init__(self, base_url="http://127.0.0.1:8080"):
        self.base_url = base_url.rstrip("/")
        self.url = f"{self.base_url}/v1/chat/completions"

    def generate(self, messages, temperature=0.2, max_tokens=500):
        payload = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {
                "enable_thinking": False
            },
        }

        response = requests.post(
            self.url,
            json=payload,
            timeout=300,
        )

        response.raise_for_status()

        data = response.json()

        return data["choices"][0]["message"]["content"]
