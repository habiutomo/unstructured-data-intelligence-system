"""Tests for text processor."""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from udis.processors.text_processor import TextProcessor
from udis.core.models import DataType, ProcessingStatus


class TestTextProcessor:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.processor = TextProcessor()

    def test_process_string_basic(self):
        result = self.processor.process_string(
            "This is a test document about artificial intelligence.",
            "test.txt",
        )
        assert result.status == ProcessingStatus.COMPLETED
        assert result.data_type == DataType.TEXT
        assert result.text_content != ""
        assert result.filename == "test.txt"

    def test_process_string_analysis(self):
        result = self.processor.process_string(
            "The good news is that this amazing technology works perfectly.",
            "test.txt",
        )
        assert result.text_analysis is not None
        assert result.text_analysis.word_count > 0
        assert result.text_analysis.sentence_count > 0
        assert result.text_analysis.sentiment in ["positive", "negative", "neutral"]

    def test_process_string_keywords(self):
        result = self.processor.process_string(
            "Machine learning algorithms process large datasets efficiently.",
            "test.txt",
        )
        assert len(result.text_analysis.keywords) > 0

    def test_process_string_entities(self):
        result = self.processor.process_string(
            "Apple Inc. was founded by Steve Jobs in California.",
            "test.txt",
        )
        assert len(result.entities) > 0
        entity_texts = [e.text for e in result.entities]
        assert any("Apple" in t for t in entity_texts)

    def test_process_string_chunks(self):
        text = "This is a sentence. " * 200
        result = self.processor.process_string(text, "test.txt")
        assert len(result.chunks) > 0

    def test_process_string_empty(self):
        result = self.processor.process_string("", "test.txt")
        assert result.status == ProcessingStatus.COMPLETED
        assert result.text_content == ""

    def test_process_string_topics_ai(self):
        result = self.processor.process_string(
            "Artificial intelligence and machine learning are transforming technology.",
            "test.txt",
        )
        assert "Artificial Intelligence" in result.text_analysis.topics

    def test_process_string_topics_finance(self):
        result = self.processor.process_string(
            "The bank released its financial report showing revenue growth.",
            "test.txt",
        )
        assert "Finance" in result.text_analysis.topics

    def test_process_string_summary(self):
        result = self.processor.process_string(
            "First sentence. Second sentence. Third sentence. Fourth sentence.",
            "test.txt",
        )
        assert result.text_analysis.summary != ""

    def test_negative_sentiment(self):
        result = self.processor.process_string(
            "This is terrible and horrible and awful. I hate the worst bad ugly sad angry broken.",
            "test.txt",
        )
        assert result.text_analysis.sentiment == "negative"

    @pytest.mark.asyncio
    async def test_process_file(self, tmp_path):
        test_file = tmp_path / "test.txt"
        test_file.write_text("Hello world. This is a test file.")
        result = await self.processor.process(test_file)
        assert result.status == ProcessingStatus.COMPLETED
        assert result.text_content == "Hello world. This is a test file."

    @pytest.mark.asyncio
    async def test_process_file_csv(self, tmp_path):
        test_file = tmp_path / "test.csv"
        test_file.write_text("name,age\nAlice,30\nBob,25")
        result = await self.processor.process(test_file)
        assert result.status == ProcessingStatus.COMPLETED
        assert "Alice" in result.text_content

    @pytest.mark.asyncio
    async def test_process_file_json(self, tmp_path):
        import json
        test_file = tmp_path / "test.json"
        test_file.write_text(json.dumps({"key": "value", "nested": {"inner": "data"}}))
        result = await self.processor.process(test_file)
        assert result.status == ProcessingStatus.COMPLETED
        assert "key" in result.text_content
