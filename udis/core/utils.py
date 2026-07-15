from __future__ import annotations

import hashlib
import mimetypes
import uuid
from pathlib import Path
from typing import Any

try:
    import magic
    HAS_MAGIC = True
except ImportError:
    HAS_MAGIC = False


def generate_id(prefix: str = "doc") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def get_file_hash(file_path: Path) -> str:
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def get_mime_type(file_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(str(file_path))
    if mime_type is None and HAS_MAGIC:
        try:
            mime_type = magic.from_file(str(file_path), mime=True)
        except Exception:
            mime_type = "application/octet-stream"
    return mime_type or "application/octet-stream"


def get_file_extension(file_path: Path) -> str:
    return file_path.suffix.lower()


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start += chunk_size - overlap
    return chunks


def format_file_size(size_bytes: int) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} PB"


def safe_filename(filename: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in filename)


def extract_text_from_html(html_content: str) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html_content, "html.parser")
    for script in soup(["script", "style"]):
        script.decompose()
    return soup.get_text(separator=" ", strip=True)


def extract_text_from_json(json_data: Any, prefix: str = "") -> str:
    texts = []
    if isinstance(json_data, dict):
        for key, value in json_data.items():
            texts.append(extract_text_from_json(value, f"{prefix}.{key}" if prefix else key))
    elif isinstance(json_data, list):
        for i, item in enumerate(json_data):
            texts.append(extract_text_from_json(item, f"{prefix}[{i}]"))
    else:
        texts.append(f"{prefix}: {json_data}" if prefix else str(json_data))
    return "\n".join(filter(None, texts))


def get_supported_formats() -> dict[str, list[str]]:
    from udis.core.config import settings

    return {
        "text": settings.processing.supported_text_formats,
        "document": settings.processing.supported_doc_formats,
        "image": settings.processing.supported_image_formats,
        "audio": settings.processing.supported_audio_formats,
        "video": settings.processing.supported_video_formats,
    }


def is_supported_format(file_path: Path) -> bool:
    ext = get_file_extension(file_path)
    all_formats = get_supported_formats()
    for format_list in all_formats.values():
        if ext in format_list:
            return True
    return False
