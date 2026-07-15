from __future__ import annotations

import time
from pathlib import Path

from loguru import logger

from udis.core.config import settings
from udis.core.models import DataType, ProcessingResult, ProcessingStatus
from udis.core.utils import get_file_extension, is_supported_format
from udis.processors.text_processor import TextProcessor
from udis.processors.document_processor import DocumentProcessor
from udis.processors.image_processor import ImageProcessor
from udis.processors.audio_processor import AudioProcessor
from udis.processors.video_processor import VideoProcessor
from udis.processors.classifier import DocumentClassifier


class ProcessingPipeline:
    def __init__(self, use_llm_classification: bool = False) -> None:
        self.text_processor = TextProcessor()
        self.document_processor = DocumentProcessor()
        self.image_processor = ImageProcessor()
        self.audio_processor = AudioProcessor()
        self.video_processor = VideoProcessor()
        self.classifier = DocumentClassifier()
        self.use_llm_classification = use_llm_classification

    async def process_file(self, file_path: Path) -> ProcessingResult:
        start_time = time.time()
        logger.info(f"Pipeline processing: {file_path.name}")

        if not file_path.exists():
            return ProcessingResult(
                document_id="",
                filename=file_path.name,
                data_type=DataType.TEXT,
                status=ProcessingStatus.FAILED,
                error=f"File not found: {file_path}",
            )

        if not is_supported_format(file_path):
            return ProcessingResult(
                document_id="",
                filename=file_path.name,
                data_type=DataType.TEXT,
                status=ProcessingStatus.FAILED,
                error=f"Unsupported file format: {file_path.suffix}",
            )

        data_type = self._determine_data_type(file_path)
        logger.info(f"Determined data type: {data_type.value}")

        result = await self._route_to_processor(file_path, data_type)

        if result.status == ProcessingStatus.COMPLETED and result.text_content:
            result.classification = await self.classifier.classify(
                result.text_content,
                use_llm=self.use_llm_classification,
            )

        result.processing_time_seconds = time.time() - start_time
        logger.info(
            f"Processed {file_path.name} in {result.processing_time_seconds:.2f}s "
            f"(status: {result.status.value})"
        )

        return result

    async def process_string(
        self,
        text: str,
        filename: str = "input.txt",
        data_type: DataType = DataType.TEXT,
    ) -> ProcessingResult:
        start_time = time.time()

        result = self.text_processor.process_string(text, filename)

        if result.text_content:
            result.classification = await self.classifier.classify(
                result.text_content,
                use_llm=self.use_llm_classification,
            )

        result.processing_time_seconds = time.time() - start_time
        return result

    async def process_batch(self, file_paths: list[Path]) -> list[ProcessingResult]:
        results = []
        for file_path in file_paths:
            result = await self.process_file(file_path)
            results.append(result)
        return results

    def _determine_data_type(self, file_path: Path) -> DataType:
        ext = get_file_extension(file_path)

        if ext in settings.processing.supported_text_formats:
            return DataType.TEXT
        elif ext in settings.processing.supported_doc_formats:
            return DataType.DOCUMENT
        elif ext in settings.processing.supported_image_formats:
            return DataType.IMAGE
        elif ext in settings.processing.supported_audio_formats:
            return DataType.AUDIO
        elif ext in settings.processing.supported_video_formats:
            return DataType.VIDEO
        else:
            return DataType.TEXT

    async def _route_to_processor(
        self, file_path: Path, data_type: DataType
    ) -> ProcessingResult:
        if data_type == DataType.TEXT:
            return await self.text_processor.process(file_path)
        elif data_type == DataType.DOCUMENT:
            return await self.document_processor.process(file_path)
        elif data_type == DataType.IMAGE:
            return await self.image_processor.process(file_path)
        elif data_type == DataType.AUDIO:
            return await self.audio_processor.process(file_path)
        elif data_type == DataType.VIDEO:
            return await self.video_processor.process(file_path)
        else:
            return ProcessingResult(
                document_id="",
                filename=file_path.name,
                data_type=data_type,
                status=ProcessingStatus.FAILED,
                error=f"No processor for data type: {data_type}",
            )
