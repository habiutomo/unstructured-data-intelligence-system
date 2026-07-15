from __future__ import annotations

import tempfile
from pathlib import Path

from loguru import logger

from udis.core.config import settings
from udis.core.models import AudioTranscription, DataType, ProcessingResult, ProcessingStatus, VideoAnalysis
from udis.core.utils import generate_id


class VideoProcessor:
    def __init__(self) -> None:
        self.audio_processor = None

    async def process(self, file_path: Path) -> ProcessingResult:
        doc_id = generate_id("vid")
        logger.info(f"Processing video: {file_path.name}")

        try:
            video_info = self._get_video_info(file_path)
            frames = self._extract_frames(file_path)
            audio_text = await self._extract_audio(file_path)

            analysis = VideoAnalysis(
                duration_seconds=video_info.get("duration", 0.0),
                fps=video_info.get("fps", 0.0),
                resolution=(video_info.get("width", 0), video_info.get("height", 0)),
                frames_analyzed=len(frames),
                scene_descriptions=frames,
                transcription=AudioTranscription(
                    text=audio_text.get("text", ""),
                    language=audio_text.get("language", "unknown"),
                ) if audio_text.get("text") else None,
            )

            text_content = audio_text.get("text", "")
            if frames:
                text_content += "\n\n--- Visual Content ---\n" + "\n".join(frames)

            return ProcessingResult(
                document_id=doc_id,
                filename=file_path.name,
                data_type=DataType.VIDEO,
                status=ProcessingStatus.COMPLETED,
                text_content=text_content,
                video_analysis=analysis,
                metadata={
                    "file_path": str(file_path),
                    "file_size": file_path.stat().st_size,
                },
            )
        except Exception as e:
            logger.error(f"Error processing video: {e}")
            return ProcessingResult(
                document_id=doc_id,
                filename=file_path.name,
                data_type=DataType.VIDEO,
                status=ProcessingStatus.FAILED,
                error=str(e),
            )

    def _get_video_info(self, file_path: Path) -> dict:
        try:
            import cv2
            cap = cv2.VideoCapture(str(file_path))
            info = {
                "fps": cap.get(cv2.CAP_PROP_FPS),
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "duration": cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(cap.get(cv2.CAP_PROP_FPS), 1),
            }
            cap.release()
            return info
        except Exception as e:
            logger.warning(f"Could not get video info: {e}")
            return {"fps": 0, "width": 0, "height": 0, "duration": 0}

    def _extract_frames(self, file_path: Path, num_frames: int = 5) -> list[str]:
        try:
            import cv2
            cap = cv2.VideoCapture(str(file_path))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if total_frames <= 0:
                return []

            frame_indices = [
                int(i * total_frames / num_frames) for i in range(num_frames)
            ]

            descriptions = []
            for idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    h, w = frame.shape[:2]
                    descriptions.append(
                        f"Frame {idx}: {w}x{h} image at {idx/max(cap.get(cv2.CAP_PROP_FPS), 1):.1f}s"
                    )

            cap.release()
            return descriptions
        except Exception as e:
            logger.warning(f"Could not extract frames: {e}")
            return []

    async def _extract_audio(self, file_path: Path) -> dict:
        try:
            import subprocess
            temp_dir = settings.storage.temp_dir
            temp_audio = Path(temp_dir) / f"{file_path.stem}_audio.wav"

            subprocess.run(
                [
                    "ffmpeg", "-i", str(file_path),
                    "-vn", "-acodec", "pcm_s16le",
                    "-ar", "16000", "-ac", "1",
                    str(temp_audio), "-y",
                ],
                capture_output=True,
                check=False,
            )

            if temp_audio.exists():
                from udis.processors.audio_processor import AudioProcessor
                processor = AudioProcessor()
                result = await processor.process(temp_audio)
                temp_audio.unlink(missing_ok=True)
                return {
                    "text": result.text_content,
                    "language": result.audio_transcription.language if result.audio_transcription else "unknown",
                }
            return {"text": "", "language": "unknown"}
        except Exception as e:
            logger.warning(f"Could not extract audio from video: {e}")
            return {"text": "", "language": "unknown"}
