from __future__ import annotations

import time
from typing import Any

import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer

from udis.core.config import settings
from udis.core.models import DataType, SearchQuery, SearchResponse, SearchResult
from udis.search.vector_store import VectorStore


class SemanticSearch:
    def __init__(self) -> None:
        self.vector_store = VectorStore()
        self._embedding_model = None

    @property
    def embedding_model(self) -> SentenceTransformer:
        if self._embedding_model is None:
            logger.info(f"Loading embedding model: {settings.llm.embedding_model}")
            self._embedding_model = SentenceTransformer(settings.llm.embedding_model)
        return self._embedding_model

    def _get_embedding(self, text: str) -> list[float]:
        embedding = self.embedding_model.encode(text)
        return embedding.tolist()

    def _get_embeddings(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.embedding_model.encode(texts)
        return embeddings.tolist()

    async def index_document(
        self,
        doc_id: str,
        text: str,
        chunks: list[str],
        metadata: dict[str, Any] | None = None,
    ) -> int:
        if not chunks:
            return 0

        embeddings = self._get_embeddings(chunks)
        return await self.vector_store.add_document(
            doc_id=doc_id,
            text=text,
            chunks=chunks,
            embeddings=embeddings,
            metadata=metadata,
        )

    async def search(self, query: SearchQuery) -> SearchResponse:
        start_time = time.time()

        query_embedding = self._get_embedding(query.query)

        where = None
        if query.data_type:
            where = {"data_type": query.data_type.value}
        if query.filters:
            where = query.filters

        raw_results = await self.vector_store.search(
            query_embedding=query_embedding,
            top_k=query.top_k * 2,
            where=where,
        )

        results = []
        seen_docs = set()

        for raw in raw_results:
            distance = raw.get("distance", 1.0)
            score = 1.0 - distance

            if score < query.min_score:
                continue

            meta = raw.get("metadata", {})
            doc_id = meta.get("document_id", "")

            if doc_id in seen_docs:
                continue
            seen_docs.add(doc_id)

            data_type_str = meta.get("data_type", "text")
            try:
                data_type = DataType(data_type_str)
            except ValueError:
                data_type = DataType.TEXT

            results.append(
                SearchResult(
                    document_id=doc_id,
                    filename=meta.get("filename", ""),
                    score=round(score, 4),
                    snippet=raw.get("document", "")[:500],
                    data_type=data_type,
                    highlights=[raw.get("document", "")[:200]],
                    metadata=meta,
                )
            )

            if len(results) >= query.top_k:
                break

        processing_time = (time.time() - start_time) * 1000

        return SearchResponse(
            query=query.query,
            results=results,
            total_results=len(results),
            processing_time_ms=round(processing_time, 2),
        )

    async def search_simple(
        self,
        query: str,
        top_k: int = 10,
        data_type: DataType | None = None,
    ) -> list[SearchResult]:
        search_query = SearchQuery(
            query=query,
            top_k=top_k,
            data_type=data_type,
        )
        response = await self.search(search_query)
        return response.results

    async def find_similar(
        self,
        doc_id: str,
        top_k: int = 5,
    ) -> list[SearchResult]:
        results = await self.vector_store.search(
            query_text="",
            top_k=top_k + 1,
            where={"document_id": doc_id},
        )

        similar = []
        for r in results:
            if r.get("metadata", {}).get("document_id") != doc_id:
                similar.append(
                    SearchResult(
                        document_id=r["metadata"].get("document_id", ""),
                        filename=r["metadata"].get("filename", ""),
                        score=round(1.0 - r.get("distance", 1.0), 4),
                        snippet=r.get("document", "")[:500],
                        data_type=DataType.TEXT,
                    )
                )
            if len(similar) >= top_k:
                break

        return similar

    async def delete_document(self, doc_id: str) -> None:
        await self.vector_store.delete_document(doc_id)

    async def get_stats(self) -> dict[str, Any]:
        count = await self.vector_store.get_document_count()
        return {
            "total_chunks": count,
            "collection": self.vector_store.collection_name,
        }
