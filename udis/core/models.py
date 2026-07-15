from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class DataType(str, Enum):
    TEXT = "text"
    DOCUMENT = "document"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"


class ProcessingStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class Entity(BaseModel):
    text: str
    label: str
    start: int = 0
    end: int = 0
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentMetadata(BaseModel):
    id: str
    filename: str
    data_type: DataType
    mime_type: str = ""
    size_bytes: int = 0
    created_at: datetime = Field(default_factory=datetime.now)
    processed_at: datetime | None = None
    status: ProcessingStatus = ProcessingStatus.PENDING
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TextAnalysis(BaseModel):
    word_count: int = 0
    sentence_count: int = 0
    language: str = "unknown"
    sentiment: str = "neutral"
    sentiment_score: float = 0.0
    keywords: list[str] = Field(default_factory=list)
    summary: str = ""
    entities: list[Entity] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)


class ClassificationResult(BaseModel):
    category: str
    subcategory: str = ""
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    labels: list[str] = Field(default_factory=list)
    probabilities: dict[str, float] = Field(default_factory=dict)


class AudioTranscription(BaseModel):
    text: str
    language: str = "unknown"
    duration_seconds: float = 0.0
    segments: list[dict[str, Any]] = Field(default_factory=list)
    words: list[dict[str, Any]] = Field(default_factory=list)


class VideoAnalysis(BaseModel):
    duration_seconds: float = 0.0
    fps: float = 0.0
    resolution: tuple[int, int] = (0, 0)
    frames_analyzed: int = 0
    scene_descriptions: list[str] = Field(default_factory=list)
    objects_detected: list[str] = Field(default_factory=list)
    transcription: AudioTranscription | None = None


class ImageAnalysis(BaseModel):
    width: int = 0
    height: int = 0
    format: str = ""
    ocr_text: str = ""
    objects_detected: list[str] = Field(default_factory=list)
    description: str = ""
    colors: list[str] = Field(default_factory=list)


class ProcessingResult(BaseModel):
    document_id: str
    filename: str
    data_type: DataType
    status: ProcessingStatus = ProcessingStatus.COMPLETED
    text_content: str = ""
    text_analysis: TextAnalysis | None = None
    classification: ClassificationResult | None = None
    image_analysis: ImageAnalysis | None = None
    audio_transcription: AudioTranscription | None = None
    video_analysis: VideoAnalysis | None = None
    entities: list[Entity] = Field(default_factory=list)
    chunks: list[str] = Field(default_factory=list)
    embeddings: list[list[float]] = Field(default_factory=list)
    processing_time_seconds: float = 0.0
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResult(BaseModel):
    document_id: str
    filename: str
    score: float = Field(ge=0.0, le=1.0)
    snippet: str = ""
    data_type: DataType
    highlights: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchQuery(BaseModel):
    query: str
    top_k: int = 10
    data_type: DataType | None = None
    filters: dict[str, Any] = Field(default_factory=dict)
    min_score: float = 0.0


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]
    total_results: int
    processing_time_ms: float


class BatchProcessingRequest(BaseModel):
    file_paths: list[str] = Field(default_factory=list)
    directory_path: str = ""
    recursive: bool = True
    tags: list[str] = Field(default_factory=list)


class BatchProcessingResponse(BaseModel):
    total_files: int
    processed: int
    failed: int
    results: list[ProcessingResult]
    processing_time_seconds: float
