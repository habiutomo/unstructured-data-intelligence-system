"""Tests for the processing pipeline."""

import pytest
from pathlib import Path

from udis.processors.pipeline import ProcessingPipeline
from udis.core.models import DataType, ProcessingStatus


class TestProcessingPipeline:
    @pytest.fixture
    def pipeline(self):
        return ProcessingPipeline()

    @pytest.mark.asyncio
    async def test_process_string(self, pipeline):
        result = await pipeline.process_string("Hello world test.", "test.txt")
        assert result.status == ProcessingStatus.COMPLETED
        assert result.data_type == DataType.TEXT
        assert result.text_content == "Hello world test."
        assert result.text_analysis is not None
        assert result.classification is not None

    @pytest.mark.asyncio
    async def test_process_file_not_found(self, pipeline):
        result = await pipeline.process_file(Path("nonexistent.txt"))
        assert result.status == ProcessingStatus.FAILED
        assert "not found" in result.error.lower()

    @pytest.mark.asyncio
    async def test_process_unsupported_format(self, pipeline, tmp_path):
        test_file = tmp_path / "test.xyz123"
        test_file.write_text("data")
        result = await pipeline.process_file(test_file)
        assert result.status == ProcessingStatus.FAILED
        assert "unsupported" in result.error.lower()

    @pytest.mark.asyncio
    async def test_process_text_file(self, pipeline, tmp_path):
        test_file = tmp_path / "test.txt"
        test_file.write_text("This is a test document.")
        result = await pipeline.process_file(test_file)
        assert result.status == ProcessingStatus.COMPLETED
        assert result.data_type == DataType.TEXT
        assert "test document" in result.text_content

    @pytest.mark.asyncio
    async def test_process_json_file(self, pipeline, tmp_path):
        import json
        test_file = tmp_path / "data.json"
        test_file.write_text(json.dumps({"key": "value", "number": 42}))
        result = await pipeline.process_file(test_file)
        assert result.status == ProcessingStatus.COMPLETED
        assert result.data_type == DataType.TEXT

    @pytest.mark.asyncio
    async def test_process_csv_file(self, pipeline, tmp_path):
        test_file = tmp_path / "data.csv"
        test_file.write_text("col1,col2\n1,2\n3,4")
        result = await pipeline.process_file(test_file)
        assert result.status == ProcessingStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_process_html_file(self, pipeline, tmp_path):
        test_file = tmp_path / "page.html"
        test_file.write_text("<html><body><p>Hello HTML</p></body></html>")
        result = await pipeline.process_file(test_file)
        assert result.status == ProcessingStatus.COMPLETED
        assert "Hello HTML" in result.text_content

    @pytest.mark.asyncio
    async def test_batch_process(self, pipeline, tmp_path):
        files = []
        for i in range(3):
            f = tmp_path / f"test_{i}.txt"
            f.write_text(f"Document {i} content.")
            files.append(f)
        results = await pipeline.process_batch(files)
        assert len(results) == 3
        assert all(r.status == ProcessingStatus.COMPLETED for r in results)

    @pytest.mark.asyncio
    async def test_classification_added(self, pipeline):
        result = await pipeline.process_string(
            "Invoice #123 for payment to the client.", "test.txt"
        )
        assert result.classification is not None
        assert result.classification.category != ""

    def test_determine_data_type(self, pipeline):
        assert pipeline._determine_data_type(Path("test.txt")) == DataType.TEXT
        assert pipeline._determine_data_type(Path("test.pdf")) == DataType.DOCUMENT
        assert pipeline._determine_data_type(Path("test.jpg")) == DataType.IMAGE
        assert pipeline._determine_data_type(Path("test.mp3")) == DataType.AUDIO
        assert pipeline._determine_data_type(Path("test.mp4")) == DataType.VIDEO
