"""Tests for the LLM client."""

import pytest
from unittest.mock import patch, AsyncMock, MagicMock
import json

from udis.llm.client import LLMClient


class TestLLMClient:
    @pytest.fixture
    def client(self):
        return LLMClient()

    def test_init(self, client):
        assert client.base_url is not None
        assert client.model is not None
        assert client.temperature >= 0
        assert client.max_tokens > 0

    @pytest.mark.asyncio
    async def test_generate(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "Test response from LLM"}
        }
        mock_response.raise_for_status = MagicMock()

        with patch("udis.llm.client.httpx.AsyncClient") as mock_httpx:
            mock_client_instance = AsyncMock()
            mock_httpx.return_value.__aenter__ = AsyncMock(return_value=mock_client_instance)
            mock_httpx.return_value.__aexit__ = AsyncMock(return_value=False)
            mock_client_instance.post = AsyncMock(return_value=mock_response)

            result = await client.generate("What is AI?")
            assert result == "Test response from LLM"

    @pytest.mark.asyncio
    async def test_generate_with_system_prompt(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "System response"}
        }
        mock_response.raise_for_status = MagicMock()

        with patch("udis.llm.client.httpx.AsyncClient") as mock_httpx:
            mock_client_instance = AsyncMock()
            mock_httpx.return_value.__aenter__ = AsyncMock(return_value=mock_client_instance)
            mock_httpx.return_value.__aexit__ = AsyncMock(return_value=False)
            mock_client_instance.post = AsyncMock(return_value=mock_response)

            result = await client.generate("Hello", system_prompt="You are helpful.")
            assert result == "System response"

            call_args = mock_client_instance.post.call_args
            payload = call_args[1]["json"]
            assert len(payload["messages"]) == 2
            assert payload["messages"][0]["role"] == "system"

    @pytest.mark.asyncio
    async def test_health_check_success(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 200

        with patch("udis.llm.client.httpx.AsyncClient") as mock_httpx:
            mock_client_instance = AsyncMock()
            mock_httpx.return_value.__aenter__ = AsyncMock(return_value=mock_client_instance)
            mock_httpx.return_value.__aexit__ = AsyncMock(return_value=False)
            mock_client_instance.get = AsyncMock(return_value=mock_response)

            result = await client.health_check()
            assert result is True

    @pytest.mark.asyncio
    async def test_health_check_failure(self, client):
        with patch("udis.llm.client.httpx.AsyncClient") as mock_httpx:
            mock_client_instance = AsyncMock()
            mock_httpx.return_value.__aenter__ = AsyncMock(return_value=mock_client_instance)
            mock_httpx.return_value.__aexit__ = AsyncMock(return_value=False)
            mock_client_instance.get = AsyncMock(side_effect=Exception("Connection refused"))

            result = await client.health_check()
            assert result is False

    @pytest.mark.asyncio
    async def test_list_models(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "models": [{"name": "llama3.1"}, {"name": "nomic-embed-text"}]
        }
        mock_response.raise_for_status = MagicMock()

        with patch("udis.llm.client.httpx.AsyncClient") as mock_httpx:
            mock_client_instance = AsyncMock()
            mock_httpx.return_value.__aenter__ = AsyncMock(return_value=mock_client_instance)
            mock_httpx.return_value.__aexit__ = AsyncMock(return_value=False)
            mock_client_instance.get = AsyncMock(return_value=mock_response)

            models = await client.list_models()
            assert models == ["llama3.1", "nomic-embed-text"]

    @pytest.mark.asyncio
    async def test_summarize(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "This is a summary of the text."}
        }
        mock_response.raise_for_status = MagicMock()

        with patch("udis.llm.client.httpx.AsyncClient") as mock_httpx:
            mock_client_instance = AsyncMock()
            mock_httpx.return_value.__aenter__ = AsyncMock(return_value=mock_client_instance)
            mock_httpx.return_value.__aexit__ = AsyncMock(return_value=False)
            mock_client_instance.post = AsyncMock(return_value=mock_response)

            result = await client.summarize("Long text to summarize.")
            assert result == "This is a summary of the text."

    @pytest.mark.asyncio
    async def test_chat(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "Hello! How can I help?"}
        }
        mock_response.raise_for_status = MagicMock()

        with patch("udis.llm.client.httpx.AsyncClient") as mock_httpx:
            mock_client_instance = AsyncMock()
            mock_httpx.return_value.__aenter__ = AsyncMock(return_value=mock_client_instance)
            mock_httpx.return_value.__aexit__ = AsyncMock(return_value=False)
            mock_client_instance.post = AsyncMock(return_value=mock_response)

            result = await client.chat("Hello!")
            assert result == "Hello! How can I help?"

    @pytest.mark.asyncio
    async def test_extract_entities(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {
                "content": '[{"text": "Apple", "label": "ORG"}, {"text": "Steve Jobs", "label": "PERSON"}]'
            }
        }
        mock_response.raise_for_status = MagicMock()

        with patch("udis.llm.client.httpx.AsyncClient") as mock_httpx:
            mock_client_instance = AsyncMock()
            mock_httpx.return_value.__aenter__ = AsyncMock(return_value=mock_client_instance)
            mock_httpx.return_value.__aexit__ = AsyncMock(return_value=False)
            mock_client_instance.post = AsyncMock(return_value=mock_response)

            entities = await client.extract_entities("Apple was founded by Steve Jobs.")
            assert len(entities) == 2
            assert entities[0]["text"] == "Apple"

    @pytest.mark.asyncio
    async def test_extract_entities_invalid_json(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "No entities found here."}
        }
        mock_response.raise_for_status = MagicMock()

        with patch("udis.llm.client.httpx.AsyncClient") as mock_httpx:
            mock_client_instance = AsyncMock()
            mock_httpx.return_value.__aenter__ = AsyncMock(return_value=mock_client_instance)
            mock_httpx.return_value.__aexit__ = AsyncMock(return_value=False)
            mock_client_instance.post = AsyncMock(return_value=mock_response)

            entities = await client.extract_entities("No entities here.")
            assert entities == []

    @pytest.mark.asyncio
    async def test_classify_text(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {
                "content": '{"category": "technology", "confidence": 0.95, "reasoning": "tech keywords"}'
            }
        }
        mock_response.raise_for_status = MagicMock()

        with patch("udis.llm.client.httpx.AsyncClient") as mock_httpx:
            mock_client_instance = AsyncMock()
            mock_httpx.return_value.__aenter__ = AsyncMock(return_value=mock_client_instance)
            mock_httpx.return_value.__aexit__ = AsyncMock(return_value=False)
            mock_client_instance.post = AsyncMock(return_value=mock_response)

            result = await client.classify_text(
                "This is about AI and software.", ["tech", "health"]
            )
            assert result["category"] == "technology"
            assert result["confidence"] == 0.95

    @pytest.mark.asyncio
    async def test_generate_with_context(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "Based on context: answer"}
        }
        mock_response.raise_for_status = MagicMock()

        with patch("udis.llm.client.httpx.AsyncClient") as mock_httpx:
            mock_client_instance = AsyncMock()
            mock_httpx.return_value.__aenter__ = AsyncMock(return_value=mock_client_instance)
            mock_httpx.return_value.__aexit__ = AsyncMock(return_value=False)
            mock_client_instance.post = AsyncMock(return_value=mock_response)

            result = await client.generate_with_context("What?", "Some context here.")
            assert result == "Based on context: answer"
