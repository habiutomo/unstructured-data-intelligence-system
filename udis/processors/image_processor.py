from __future__ import annotations

from pathlib import Path

import pytesseract
from loguru import logger
from PIL import Image

from udis.core.config import settings
from udis.core.models import DataType, ImageAnalysis, ProcessingResult, ProcessingStatus
from udis.core.utils import generate_id


class ImageProcessor:
    def __init__(self) -> None:
        if settings.ocr.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = settings.ocr.tesseract_cmd

    async def process(self, file_path: Path) -> ProcessingResult:
        doc_id = generate_id("img")
        logger.info(f"Processing image: {file_path.name}")

        try:
            img = Image.open(file_path)
            analysis = self._analyze_image(img, file_path)

            return ProcessingResult(
                document_id=doc_id,
                filename=file_path.name,
                data_type=DataType.IMAGE,
                status=ProcessingStatus.COMPLETED,
                text_content=analysis.ocr_text,
                image_analysis=analysis,
                metadata={
                    "file_path": str(file_path),
                    "file_size": file_path.stat().st_size,
                },
            )
        except Exception as e:
            logger.error(f"Error processing image: {e}")
            return ProcessingResult(
                document_id=doc_id,
                filename=file_path.name,
                data_type=DataType.IMAGE,
                status=ProcessingStatus.FAILED,
                error=str(e),
            )

    def _analyze_image(self, img: Image.Image, file_path: Path) -> ImageAnalysis:
        width, height = img.size
        fmt = file_path.suffix.upper().strip(".")

        ocr_text = self._perform_ocr(img)

        colors = self._extract_dominant_colors(img)

        return ImageAnalysis(
            width=width,
            height=height,
            format=fmt,
            ocr_text=ocr_text,
            colors=colors,
        )

    def _perform_ocr(self, img: Image.Image) -> str:
        try:
            languages = "+".join(settings.ocr.languages)
            text = pytesseract.image_to_string(img, lang=languages)
            return text.strip()
        except Exception as e:
            logger.warning(f"OCR failed: {e}")
            return ""

    def _extract_dominant_colors(self, img: Image.Image, num_colors: int = 5) -> list[str]:
        try:
            img_rgb = img.convert("RGB")
            img_small = img_rgb.resize((100, 100))
            pixels = list(img_small.getdata())

            from collections import Counter
            color_counts = Counter(pixels)
            dominant = color_counts.most_common(num_colors)

            return [f"rgb({r},{g},{b})" for (r, g, b), _ in dominant]
        except Exception:
            return []
