"""
LLM Service Module with Ollama Local Models & Guardrail Validations.
"""

import json
import collections
import collections.abc
if not hasattr(collections, "MutableSet"):
    collections.MutableSet = collections.abc.MutableSet
if not hasattr(collections, "Mapping"):
    collections.Mapping = collections.abc.Mapping
if not hasattr(collections, "MutableMapping"):
    collections.MutableMapping = collections.abc.MutableMapping

from typing import Dict, Any, Optional, List
from backend.src.config import settings
from backend.src.rag.guardrails import AIGuardrails
from backend.src.models.schemas import DocumentChunk

try:
    import ollama
    OLLAMA_SDK_AVAILABLE = True
except Exception:
    OLLAMA_SDK_AVAILABLE = False


class OllamaLLMService:
    def __init__(self, model_name: str = None):
        self.model_name = model_name or settings.OLLAMA_MODEL
        if self.model_name == "qwen2.5":
            self.model_name = "mistral:latest"

    def is_available(self) -> bool:
        if not OLLAMA_SDK_AVAILABLE:
            return False
        try:
            import urllib.request
            req = urllib.request.Request(f"{settings.OLLAMA_BASE_URL}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=0.4) as resp:
                return resp.status == 200
        except Exception:
            return False

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        retrieved_chunks: Optional[List[DocumentChunk]] = None
    ) -> Dict[str, Any]:
        """
        Generates text completion using local Ollama model with Guardrails validation.
        Returns a dict containing response text and guardrails metadata.
        """
        # 1. Input Guardrails Sanitization
        input_guard = AIGuardrails.sanitize_input(prompt)
        if input_guard["is_injection_risk"]:
            return {
                "content": "⚠️ Request rejected by AI Guardrails: Security injection attempt detected.",
                "guardrails": input_guard
            }

        if not self.is_available():
            raise RuntimeError(f"Ollama local service is not responding at {settings.OLLAMA_BASE_URL}")

        client = ollama.Client(host=settings.OLLAMA_BASE_URL)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": input_guard["sanitized_query"]})

        response = client.chat(model=self.model_name, messages=messages)
        content = response.get("message", {}).get("content", "")

        # 2. Output Guardrails Validation
        output_guard = AIGuardrails.validate_output(content, retrieved_chunks or [])

        return {
            "content": content,
            "input_guardrails": input_guard,
            "output_guardrails": output_guard
        }

    def generate_json(self, prompt: str, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """Generates structured JSON output using local Ollama model."""
        json_system = (system_prompt or "") + "\nRespond STRICTLY with valid JSON. Do not include markdown headers or commentary."
        result = self.generate(prompt, json_system)
        raw_output = result.get("content", "")
        
        # Clean markdown fenced code blocks if present
        cleaned = raw_output.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        
        return json.loads(cleaned.strip())
