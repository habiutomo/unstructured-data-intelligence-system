"""Tests for document processor (PDF, DOCX, PPTX, XLSX)."""

import pytest
from pathlib import Path

from udis.processors.document_processor import DocumentProcessor
from udis.core.models import DataType, ProcessingStatus


class TestDocumentProcessor:
    @pytest.fixture
    def processor(self):
        return DocumentProcessor()

    @pytest.mark.asyncio
    async def test_process_pdf(self, processor, tmp_path):
        try:
            from reportlab.pdfgen import canvas
            pdf_path = tmp_path / "test.pdf"
            c = canvas.Canvas(str(pdf_path))
            c.drawString(100, 750, "Test PDF content")
            c.save()
            result = await processor.process(pdf_path)
            assert result.status == ProcessingStatus.COMPLETED
            assert result.data_type == DataType.DOCUMENT
        except ImportError:
            pytest.skip("reportlab not installed")

    @pytest.mark.asyncio
    async def test_process_docx(self, processor, tmp_path):
        try:
            from docx import Document
            docx_path = tmp_path / "test.docx"
            doc = Document()
            doc.add_paragraph("Test DOCX content")
            doc.save(str(docx_path))
            result = await processor.process(docx_path)
            assert result.status == ProcessingStatus.COMPLETED
            assert result.data_type == DataType.DOCUMENT
            assert "Test DOCX content" in result.text_content
        except ImportError:
            pytest.skip("python-docx not installed")

    @pytest.mark.asyncio
    async def test_process_xlsx(self, processor, tmp_path):
        try:
            import openpyxl
            xlsx_path = tmp_path / "test.xlsx"
            wb = openpyxl.Workbook()
            ws = wb.active
            ws["A1"] = "Name"
            ws["B1"] = "Age"
            ws["A2"] = "Alice"
            ws["B2"] = 30
            wb.save(str(xlsx_path))
            result = await processor.process(xlsx_path)
            assert result.status == ProcessingStatus.COMPLETED
            assert "Alice" in result.text_content
        except ImportError:
            pytest.skip("openpyxl not installed")

    @pytest.mark.asyncio
    async def test_process_unsupported(self, processor, tmp_path):
        test_file = tmp_path / "test.xyz"
        test_file.write_text("data")
        result = await processor.process(test_file)
        assert result.status == ProcessingStatus.FAILED
        assert "unsupported" in result.error.lower()
