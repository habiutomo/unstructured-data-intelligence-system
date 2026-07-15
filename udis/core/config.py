from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings


BASE_DIR = Path(__file__).resolve().parent.parent.parent
CONFIG_DIR = BASE_DIR / "config"


class AppConfig(BaseSettings):
    name: str = "Unstructured Data Intelligence System"
    version: str = "1.0.0"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8000


class StorageConfig(BaseSettings):
    upload_dir: Path = BASE_DIR / "data" / "uploads"
    processed_dir: Path = BASE_DIR / "data" / "processed"
    chroma_dir: Path = BASE_DIR / "data" / "chroma"
    temp_dir: Path = BASE_DIR / "data" / "temp"


class LLMConfig(BaseSettings):
    provider: str = "ollama"
    base_url: str = "http://localhost:11434"
    model: str = "llama3.1"
    embedding_model: str = "nomic-embed-text"
    temperature: float = 0.3
    max_tokens: int = 4096
    timeout: int = 120


class OCRConfig(BaseSettings):
    engine: str = "tesseract"
    languages: list[str] = Field(default_factory=lambda: ["eng", "ind"])
    tesseract_cmd: str | None = None


class AudioConfig(BaseSettings):
    whisper_model: str = "base"
    language: str = "en"
    chunk_length: int = 30


class SearchConfig(BaseSettings):
    vector_store: str = "chromadb"
    collection_name: str = "documents"
    top_k: int = 10
    similarity_threshold: float = 0.5


class ProcessingConfig(BaseSettings):
    max_file_size_mb: int = 100
    supported_text_formats: list[str] = Field(
        default_factory=lambda: [".txt", ".md", ".csv", ".json", ".xml", ".html"]
    )
    supported_doc_formats: list[str] = Field(
        default_factory=lambda: [".pdf", ".docx", ".pptx", ".xlsx"]
    )
    supported_image_formats: list[str] = Field(
        default_factory=lambda: [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"]
    )
    supported_audio_formats: list[str] = Field(
        default_factory=lambda: [".mp3", ".wav", ".flac", ".ogg", ".m4a"]
    )
    supported_video_formats: list[str] = Field(
        default_factory=lambda: [".mp4", ".avi", ".mov", ".mkv", ".webm"]
    )


class LoggingConfig(BaseSettings):
    level: str = "INFO"
    format: str = (
        "{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {name}:{function}:{line} - {message}"
    )
    rotation: str = "10 MB"
    retention: str = "30 days"


class Settings(BaseSettings):
    app: AppConfig = Field(default_factory=AppConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    model_config = {"env_prefix": "", "env_file": ".env", "extra": "ignore"}


def load_yaml_config(config_path: Path | None = None) -> dict[str, Any]:
    if config_path is None:
        config_path = CONFIG_DIR / "settings.yaml"
    if config_path.exists():
        with open(config_path) as f:
            return yaml.safe_load(f) or {}
    return {}


def get_settings() -> Settings:
    yaml_config = load_yaml_config()
    return Settings(**yaml_config)


settings = get_settings()


def ensure_directories() -> None:
    dirs = [
        settings.storage.upload_dir,
        settings.storage.processed_dir,
        settings.storage.chroma_dir,
        settings.storage.temp_dir,
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
