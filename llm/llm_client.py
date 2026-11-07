import json

from llm.providers.qwen_local import QwenLocalProvider
from llm.prompts import SYSTEM_PROMPT


class LLMClient:
    def __init__(self, provider=None):
        self.provider = provider or QwenLocalProvider()

    def analyze(self, transcript):
        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": (
                    "Analyze the following meeting transcript.\n\n"
                    f"{transcript}"
                ),
            },
        ]

        response = self.provider.generate(
            messages,
            temperature=0.2,
            max_tokens=500,
        )

        return self._parse_json(response)

    @staticmethod
    def _parse_json(response):
        response = response.strip()

        # Handle accidental markdown code fences.
        if response.startswith("```"):
            lines = response.splitlines()

            if lines and lines[0].startswith("```"):
                lines = lines[1:]

            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]

            response = "\n".join(lines).strip()

        return json.loads(response)
