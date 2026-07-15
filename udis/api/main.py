from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from udis.core.config import settings, ensure_directories
from udis.core.models import (
    BatchProcessingRequest,
    DataType,
    ProcessingResult,
    SearchQuery,
    SearchResponse,
)
from udis.processors.pipeline import ProcessingPipeline
from udis.search.semantic_search import SemanticSearch


def create_app() -> FastAPI:
    ensure_directories()

    app = FastAPI(
        title=settings.app.name,
        version=settings.app.version,
        description="Multi-modal unstructured data intelligence system with local LLM integration",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    pipeline = ProcessingPipeline()
    search_engine = SemanticSearch()

    @app.get("/")
    async def root() -> dict[str, str]:
        return {
            "name": settings.app.name,
            "version": settings.app.version,
            "status": "running",
        }

    @app.get("/health")
    async def health_check() -> dict[str, Any]:
        from udis.llm.client import LLMClient
        llm = LLMClient()
        llm_healthy = await llm.health_check()

        search_stats = await search_engine.get_stats()

        return {
            "status": "healthy",
            "llm_connected": llm_healthy,
            "search_stats": search_stats,
        }

    @app.post("/process/text")
    async def process_text(
        text: str = "",
        filename: str = "input.txt",
    ) -> ProcessingResult:
        if not text:
            raise HTTPException(status_code=400, detail="Text content is required")
        return await pipeline.process_string(text, filename)

    @app.post("/process/file")
    async def process_file(
        file: UploadFile = File(...),
        tags: str = "",
    ) -> ProcessingResult:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Filename is required")

        upload_dir = Path(settings.storage.upload_dir)
        file_path = upload_dir / file.filename

        content = await file.read()
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(content)

        result = await pipeline.process_file(file_path)

        if result.status.value == "completed":
            try:
                await search_engine.index_document(
                    doc_id=result.document_id,
                    text=result.text_content,
                    chunks=result.chunks,
                    metadata={
                        "filename": result.filename,
                        "data_type": result.data_type.value,
                        "tags": tags.split(",") if tags else [],
                    },
                )
            except Exception as e:
                logger.warning(f"Failed to index document: {e}")

        return result

    @app.post("/process/batch")
    async def process_batch(
        request: BatchProcessingRequest,
    ) -> dict[str, Any]:
        start_time = time.time()
        results = []

        paths = [Path(p) for p in request.file_paths]

        if request.directory_path:
            dir_path = Path(request.directory_path)
            if dir_path.exists():
                pattern = "**/*" if request.recursive else "*"
                for f in dir_path.glob(pattern):
                    if f.is_file():
                        paths.append(f)

        for file_path in paths:
            result = await pipeline.process_file(file_path)
            if result.status.value == "completed":
                try:
                    await search_engine.index_document(
                        doc_id=result.document_id,
                        text=result.text_content,
                        chunks=result.chunks,
                        metadata={
                            "filename": result.filename,
                            "data_type": result.data_type.value,
                            "tags": request.tags,
                        },
                    )
                except Exception as e:
                    logger.warning(f"Failed to index: {e}")
            results.append(result)

        processed = sum(1 for r in results if r.status.value == "completed")
        return {
            "total_files": len(results),
            "processed": processed,
            "failed": len(results) - processed,
            "results": [r.model_dump() for r in results],
            "processing_time_seconds": round(time.time() - start_time, 2),
        }

    @app.post("/search")
    async def search(query: SearchQuery) -> SearchResponse:
        return await search_engine.search(query)

    @app.get("/search/simple")
    async def search_simple(
        q: str = Query(..., description="Search query"),
        top_k: int = Query(10, ge=1, le=100),
        data_type: DataType | None = Query(None),
    ) -> list[dict[str, Any]]:
        results = await search_engine.search_simple(q, top_k, data_type)
        return [r.model_dump() for r in results]

    @app.get("/search/stats")
    async def search_stats() -> dict[str, Any]:
        return await search_engine.get_stats()

    @app.delete("/documents/{doc_id}")
    async def delete_document(doc_id: str) -> dict[str, str]:
        await search_engine.delete_document(doc_id)
        return {"status": "deleted", "document_id": doc_id}

    @app.post("/llm/generate")
    async def llm_generate(
        prompt: str,
        system_prompt: str = "",
    ) -> dict[str, str]:
        from udis.llm.client import LLMClient
        llm = LLMClient()
        response = await llm.generate(prompt, system_prompt)
        return {"response": response}

    @app.post("/llm/summarize")
    async def llm_summarize(
        text: str,
        max_length: int = 200,
    ) -> dict[str, str]:
        from udis.llm.client import LLMClient
        llm = LLMClient()
        summary = await llm.summarize(text, max_length)
        return {"summary": summary}

    @app.post("/llm/classify")
    async def llm_classify(
        text: str,
        categories: list[str] = Query(default=[]),
    ) -> dict[str, Any]:
        from udis.llm.client import LLMClient
        llm = LLMClient()
        result = await llm.classify_text(text, categories)
        return result

    @app.post("/llm/entities")
    async def llm_entities(text: str) -> list[dict[str, str]]:
        from udis.llm.client import LLMClient
        llm = LLMClient()
        entities = await llm.extract_entities(text)
        return entities

    @app.post("/llm/chat")
    async def llm_chat(
        message: str,
        history: list[dict[str, str]] = [],
    ) -> dict[str, str]:
        from udis.llm.client import LLMClient
        llm = LLMClient()
        response = await llm.chat(message, history)
        return {"response": response}

    @app.get("/llm/models")
    async def list_models() -> list[str]:
        from udis.llm.client import LLMClient
        llm = LLMClient()
        return await llm.list_models()

    return app
