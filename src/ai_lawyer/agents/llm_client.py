"""
Gemini LLM Client wrapper for AI Lawyer Multi-Agent System.
"""

import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)

MODELS_CHAIN = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
]

class GeminiLegalClient:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.client = None
        self._init_client()

    def _init_client(self):
        if not self.api_key:
            return
        try:
            from google import genai
            self.client = genai.Client(api_key=self.api_key)
        except Exception as e:
            logger.warning(f"Could not initialize Gemini Client: {e}")

    def generate(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        if not self.client:
            return "AI Lawyer engine offline: Please ensure GEMINI_API_KEY is configured in your environment."

        full_prompt = prompt
        if system_instruction:
            full_prompt = f"System Instruction: {system_instruction}\n\n{prompt}"

        for model in MODELS_CHAIN:
            try:
                res = self.client.models.generate_content(
                    model=model,
                    contents=full_prompt
                )
                if res and res.text:
                    return res.text.strip()
            except Exception as e:
                logger.warning(f"Model {model} failed: {e}")
                continue

        return "Legal synthesis service temporarily unavailable. Please retry in a few moments."
