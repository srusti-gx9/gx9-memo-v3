from llm.llm_client import LLMClient


class MeetingIntelligence:
    def __init__(self, llm_client=None):
        self.llm_client = llm_client or LLMClient()

    def analyze(self, transcript):
        if not transcript or not transcript.strip():
            raise ValueError("Meeting transcript is empty.")

        return self.llm_client.analyze(transcript)
