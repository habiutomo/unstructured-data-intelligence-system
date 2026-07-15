from __future__ import annotations

from pathlib import Path

from loguru import logger

from udis.core.config import settings
from udis.core.models import AudioTranscription, DataType, ProcessingResult, ProcessingStatus
from udis.core.utils import generate_id

try:
    import whisper
    HAS_WHISPER = True
except ImportError:
    HAS_WHISPER = False
    logger.warning("whisper not installed. Audio processing will use fallback.")


class AudioProcessor:
    def __init__(self) -> None:
        self.model = None

    def _get_model(self):
        if not HAS_WHISPER:
            raise RuntimeError(
                "whisper is not installed. Install it with: pip install openai-whisper"
            )
        if self.model is None:
            logger.info(f"Loading whisper model: {settings.audio.whisper_model}")
            self.model = whisper.load_model(settings.audio.whisper_model)
        return self.model

    async def process(self, file_path: Path) -> ProcessingResult:
        doc_id = generate_id("aud")
        logger.info(f"Processing audio: {file_path.name}")

        if not HAS_WHISPER:
            return ProcessingResult(
                document_id=doc_id,
                filename=file_path.name,
                data_type=DataType.AUDIO,
                status=ProcessingStatus.FAILED,
                error="whisper is not installed. Install with: pip install openai-whisper",
            )

        try:
            transcription = self._transcribe(file_path)
            duration = self._get_duration(file_path)

            return ProcessingResult(
                document_id=doc_id,
                filename=file_path.name,
                data_type=DataType.AUDIO,
                status=ProcessingStatus.COMPLETED,
                text_content=transcription.get("text", ""),
                audio_transcription=AudioTranscription(
                    text=transcription.get("text", ""),
                    language=transcription.get("language", settings.audio.language),
                    duration_seconds=duration,
                    segments=[
                        {
                            "start": seg["start"],
                            "end": seg["end"],
                            "text": seg["text"],
                        }
                        for seg in transcription.get("segments", [])
                    ],
                ),
                metadata={
                    "file_path": str(file_path),
                    "file_size": file_path.stat().st_size,
                },
            )
        except Exception as e:
            logger.error(f"Error processing audio: {e}")
            return ProcessingResult(
                document_id=doc_id,
                filename=file_path.name,
                data_type=DataType.AUDIO,
                status=ProcessingStatus.FAILED,
                error=str(e),
            )

    def _transcribe(self, file_path: Path) -> dict:
        model = self._get_model()
        result = model.transcribe(
            str(file_path),
            language=settings.audio.language,
        )
        return result

    def _get_duration(self, file_path: Path) -> float:
        try:
            import librosa
            duration = librosa.get_duration(filename=str(file_path))
            return duration
        except Exception:
            return 0.0
