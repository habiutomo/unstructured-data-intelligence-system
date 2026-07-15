"""Tests for core utilities and models."""

import pytest
from pathlib import Path

from udis.core.utils import (
    chunk_text,
    extract_text_from_html,
    extract_text_from_json,
    format_file_size,
    generate_id,
    get_file_extension,
    is_supported_format,
    safe_filename,
)
from udis.core.models import (
    AudioTranscription,
    BatchProcessingRequest,
    BatchProcessingResponse,
    ClassificationResult,
    DataType,
    DocumentMetadata,
    Entity,
    ImageAnalysis,
    ProcessingResult,
    ProcessingStatus,
    SearchQuery,
    SearchResult,
    SearchResponse,
    TextAnalysis,
    VideoAnalysis,
)


class TestGenerateId:
    def test_unique_ids(self):
        ids = {generate_id() for _ in range(100)}
        assert len(ids) == 100

    def test_default_prefix(self):
        assert generate_id().startswith("doc_")

    def test_custom_prefix(self):
        assert generate_id("txt").startswith("txt_")
        assert generate_id("img").startswith("img_")


class TestChunkText:
    def test_basic_chunking(self):
        text = "word " * 500
        chunks = chunk_text(text, chunk_size=100, overlap=20)
        assert len(chunks) > 1
        assert all(c.strip() for c in chunks)

    def test_empty_text(self):
        assert chunk_text("") == []

    def test_short_text_single_chunk(self):
        text = "Hello world"
        chunks = chunk_text(text, chunk_size=1000)
        assert len(chunks) == 1
        assert chunks[0] == "Hello world"

    def test_whitespace_only(self):
        assert chunk_text("   ") == []


class TestFormatFileSize:
    def test_zero(self):
        assert format_file_size(0) == "0.0 B"

    def test_bytes(self):
        assert format_file_size(500) == "500.0 B"

    def test_kilobytes(self):
        assert format_file_size(1024) == "1.0 KB"

    def test_megabytes(self):
        assert format_file_size(1048576) == "1.0 MB"

    def test_gigabytes(self):
        assert format_file_size(1073741824) == "1.0 GB"

    def test_terabytes(self):
        assert format_file_size(1099511627776) == "1.0 TB"


class TestGetFileExtension:
    def test_txt(self):
        assert get_file_extension(Path("test.txt")) == ".txt"

    def test_uppercase(self):
        assert get_file_extension(Path("test.PDF")) == ".pdf"

    def test_no_extension(self):
        assert get_file_extension(Path("test")) == ""

    def test_multiple_dots(self):
        assert get_file_extension(Path("archive.tar.gz")) == ".gz"


class TestSafeFilename:
    def test_normal(self):
        assert safe_filename("hello.txt") == "hello.txt"

    def test_spaces(self):
        assert safe_filename("hello world.txt") == "hello_world.txt"

    def test_special_chars(self):
        assert safe_filename("file@#$%.txt") == "file____.txt"

    def test_unicode(self):
        result = safe_filename("test_文件.txt")
        assert "test_" in result


class TestExtractTextFromHtml:
    def test_basic_html(self):
        html = "<html><body><p>Hello World</p></body></html>"
        assert extract_text_from_html(html) == "Hello World"

    def test_strips_scripts(self):
        html = "<html><body><script>var x=1;</script><p>Content</p></body></html>"
        text = extract_text_from_html(html)
        assert "Content" in text
        assert "var x" not in text

    def test_strips_styles(self):
        html = "<html><style>.cls{color:red;}</style><p>Text</p></html>"
        text = extract_text_from_html(html)
        assert "Text" in text


class TestExtractTextFromJson:
    def test_flat_dict(self):
        data = {"name": "John", "age": 30}
        text = extract_text_from_json(data)
        assert "name: John" in text
        assert "age: 30" in text

    def test_nested_dict(self):
        data = {"person": {"name": "John"}}
        text = extract_text_from_json(data)
        assert "person.name: John" in text

    def test_list(self):
        data = {"items": ["a", "b", "c"]}
        text = extract_text_from_json(data)
        assert "a" in text

    def test_string_value(self):
        text = extract_text_from_json("hello")
        assert "hello" in text


class TestIsSupportedFormat:
    def test_txt(self):
        assert is_supported_format(Path("test.txt")) is True

    def test_pdf(self):
        assert is_supported_format(Path("test.pdf")) is True

    def test_jpg(self):
        assert is_supported_format(Path("test.jpg")) is True

    def test_mp3(self):
        assert is_supported_format(Path("test.mp3")) is True

    def test_mp4(self):
        assert is_supported_format(Path("test.mp4")) is True

    def test_unknown(self):
        assert is_supported_format(Path("test.xyz123")) is False


class TestModels:
    def test_entity_defaults(self):
        e = Entity(text="Apple", label="ORG")
        assert e.confidence == 1.0
        assert e.start == 0

    def test_document_metadata_defaults(self):
        meta = DocumentMetadata(id="doc_1", filename="test.pdf", data_type=DataType.DOCUMENT)
        assert meta.status == ProcessingStatus.PENDING
        assert meta.tags == []

    def test_text_analysis_defaults(self):
        ta = TextAnalysis()
        assert ta.word_count == 0
        assert ta.summary == ""

    def test_classification_result_defaults(self):
        cr = ClassificationResult(category="test")
        assert cr.confidence == 0.0
        assert cr.labels == []

    def test_processing_result_completed(self):
        pr = ProcessingResult(
            document_id="doc_1",
            filename="test.txt",
            data_type=DataType.TEXT,
            status=ProcessingStatus.COMPLETED,
        )
        assert pr.error is None
        assert pr.chunks == []

    def test_search_query_defaults(self):
        sq = SearchQuery(query="test")
        assert sq.top_k == 10
        assert sq.min_score == 0.0
        assert sq.filters == {}

    def test_search_result_score_range(self):
        sr = SearchResult(
            document_id="d1",
            filename="f.txt",
            score=0.5,
            data_type=DataType.TEXT,
        )
        assert 0.0 <= sr.score <= 1.0

    def test_batch_processing_request_defaults(self):
        bpr = BatchProcessingRequest()
        assert bpr.file_paths == []
        assert bpr.recursive is True

    def test_audio_transcription_defaults(self):
        at = AudioTranscription(text="hello")
        assert at.language == "unknown"
        assert at.duration_seconds == 0.0

    def test_video_analysis_defaults(self):
        va = VideoAnalysis()
        assert va.resolution == (0, 0)
        assert va.scene_descriptions == []

    def test_image_analysis_defaults(self):
        ia = ImageAnalysis()
        assert ia.width == 0
        assert ia.ocr_text == ""

    def test_search_response(self):
        sr = SearchResponse(
            query="test",
            results=[],
            total_results=0,
            processing_time_ms=1.0,
        )
        assert sr.total_results == 0
