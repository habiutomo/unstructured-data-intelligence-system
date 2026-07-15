from __future__ import annotations

from pathlib import Path

from loguru import logger

from udis.core.config import settings
from udis.core.models import DataType, ProcessingResult, ProcessingStatus
from udis.core.utils import chunk_text, generate_id


class DocumentProcessor:
    async def process(self, file_path: Path) -> ProcessingResult:
        doc_id = generate_id("doc")
        logger.info(f"Processing document: {file_path.name}")

        try:
            text_content = self._extract_text(file_path)
            chunks = chunk_text(text_content)

            return ProcessingResult(
                document_id=doc_id,
                filename=file_path.name,
                data_type=DataType.DOCUMENT,
                status=ProcessingStatus.COMPLETED,
                text_content=text_content,
                chunks=chunks,
                metadata={
                    "file_path": str(file_path),
                    "file_size": file_path.stat().st_size,
                    "format": file_path.suffix.lower(),
                },
            )
        except Exception as e:
            logger.error(f"Error processing document: {e}")
            return ProcessingResult(
                document_id=doc_id,
                filename=file_path.name,
                data_type=DataType.DOCUMENT,
                status=ProcessingStatus.FAILED,
                error=str(e),
            )

    def _extract_text(self, file_path: Path) -> str:
        ext = file_path.suffix.lower()

        if ext == ".pdf":
            return self._extract_pdf(file_path)
        elif ext == ".docx":
            return self._extract_docx(file_path)
        elif ext == ".pptx":
            return self._extract_pptx(file_path)
        elif ext == ".xlsx":
            return self._extract_xlsx(file_path)
        else:
            raise ValueError(f"Unsupported document format: {ext}")

    def _extract_pdf(self, file_path: Path) -> str:
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        text_parts = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                text_parts.append(text)
        return "\n\n".join(text_parts)

    def _extract_docx(self, file_path: Path) -> str:
        from docx import Document

        doc = Document(str(file_path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]

        for table in doc.tables:
            for row in table.rows:
                row_text = [cell.text.strip() for cell in row.cells]
                if any(row_text):
                    paragraphs.append(" | ".join(row_text))

        return "\n\n".join(paragraphs)

    def _extract_pptx(self, file_path: Path) -> str:
        from pptx import Presentation

        prs = Presentation(str(file_path))
        texts = []
        for slide_num, slide in enumerate(prs.slides, 1):
            slide_texts = [f"--- Slide {slide_num} ---"]
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for paragraph in shape.text_frame.paragraphs:
                        text = paragraph.text.strip()
                        if text:
                            slide_texts.append(text)
                if shape.has_table:
                    for row in shape.table.rows:
                        row_text = [cell.text.strip() for cell in row.cells]
                        if any(row_text):
                            slide_texts.append(" | ".join(row_text))
            if len(slide_texts) > 1:
                texts.append("\n".join(slide_texts))
        return "\n\n".join(texts)

    def _extract_xlsx(self, file_path: Path) -> str:
        import pandas as pd

        xls = pd.ExcelFile(str(file_path))
        all_sheets = []
        for sheet_name in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name=sheet_name)
            sheet_text = f"--- Sheet: {sheet_name} ---\n{df.to_string(index=False)}"
            all_sheets.append(sheet_text)
        return "\n\n".join(all_sheets)
