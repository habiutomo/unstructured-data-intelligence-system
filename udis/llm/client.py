from __future__ import annotations

import json
import re
from typing import Any

import httpx
from loguru import logger

from udis.core.config import settings


class LLMClient:
    def __init__(self) -> None:
        self.base_url = settings.llm.base_url
        self.model = settings.llm.model
        self.embedding_model = settings.llm.embedding_model
        self.temperature = settings.llm.temperature
        self.max_tokens = settings.llm.max_tokens
        self.timeout = settings.llm.timeout

    async def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature or self.temperature,
                "num_predict": max_tokens or self.max_tokens,
            },
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
                return data.get("message", {}).get("content", "")
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            raise

    async def generate_with_context(
        self,
        query: str,
        context: str,
        system_prompt: str = "",
    ) -> str:
        prompt = f"""Based on the following context, answer the question.

Context:
{context}

Question: {query}

Answer:"""

        if not system_prompt:
            system_prompt = (
                "You are a helpful AI assistant that analyzes unstructured data. "
                "Provide accurate, concise, and well-structured answers based on the given context."
            )

        return await self.generate(prompt, system_prompt)

    async def summarize(self, text: str, max_length: int = 200) -> str:
        prompt = f"""Summarize the following text in approximately {max_length} words.
Focus on the key points and main ideas.

Text:
{text[:5000]}

Summary:"""

        system_prompt = "You are an expert summarizer. Be concise and accurate."
        return await self.generate(prompt, system_prompt)

    async def extract_entities(self, text: str) -> list[dict[str, str]]:
        prompt = f"""Extract all named entities from the following text.
For each entity, provide:
- text: the entity text
- label: the entity type (PERSON, ORGANIZATION, LOCATION, DATE, etc.)

Text:
{text[:5000]}

Return as a JSON array:
[{{"text": "...", "label": "..."}}]"""

        system_prompt = "You are an expert at extracting named entities. Return valid JSON only."
        response = await self.generate(prompt, system_prompt)

        try:
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except Exception:
            logger.warning("Failed to parse entity extraction response")
        return []

    async def classify_text(self, text: str, categories: list[str]) -> dict[str, Any]:
        prompt = f"""Classify the following text into one of these categories: {', '.join(categories)}

Text:
{text[:3000]}

Return JSON:
{{"category": "...", "confidence": 0.95, "reasoning": "..."}}"""

        system_prompt = "You are an expert text classifier. Return valid JSON only."
        response = await self.generate(prompt, system_prompt)

        try:
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except Exception:
            logger.warning("Failed to parse classification response")
        return {"category": "unknown", "confidence": 0.0, "reasoning": ""}

    async def chat(
        self,
        message: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        messages = history or []
        messages.append({"role": "user", "content": message})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
            },
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
                return data.get("message", {}).get("content", "")
        except Exception as e:
            logger.error(f"LLM chat failed: {e}")
            raise

    async def health_check(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                return response.status_code == 200
        except Exception:
            return False

    async def list_models(self) -> list[str]:
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
                data = response.json()
                return [m["name"] for m in data.get("models", [])]
        except Exception as e:
            logger.error(f"Failed to list models: {e}")
            return []
