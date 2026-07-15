from __future__ import annotations

from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from loguru import logger

from udis.core.config import settings


class VectorStore:
    def __init__(self, collection_name: str | None = None) -> None:
        self.collection_name = collection_name or settings.search.collection_name
        self.client = chromadb.PersistentClient(
            path=str(settings.storage.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"VectorStore initialized: {self.collection_name}")

    async def add_document(
        self,
        doc_id: str,
        text: str,
        chunks: list[str],
        embeddings: list[list[float]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        if not chunks:
            return 0

        ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
        metadatas = []
        for i, chunk in enumerate(chunks):
            meta = {
                "document_id": doc_id,
                "chunk_index": i,
                "total_chunks": len(chunks),
            }
            if metadata:
                meta.update(metadata)
            metadatas.append(meta)

        if embeddings:
            self.collection.add(
                ids=ids,
                documents=chunks,
                embeddings=embeddings,
                metadatas=metadatas,
            )
        else:
            self.collection.add(
                ids=ids,
                documents=chunks,
                metadatas=metadatas,
            )

        logger.info(f"Added {len(chunks)} chunks for document {doc_id}")
        return len(chunks)

    async def search(
        self,
        query_embedding: list[float] | None = None,
        query_text: str | None = None,
        top_k: int | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        top_k = top_k or settings.search.top_k

        kwargs: dict[str, Any] = {"n_results": top_k}

        if query_embedding:
            kwargs["query_embeddings"] = [query_embedding]
        elif query_text:
            kwargs["query_texts"] = [query_text]
        else:
            raise ValueError("Either query_embedding or query_text must be provided")

        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)

        formatted = []
        if results and results.get("documents"):
            for i, doc in enumerate(results["documents"][0]):
                formatted.append({
                    "id": results["ids"][0][i] if results.get("ids") else "",
                    "document": doc,
                    "metadata": results["metadatas"][0][i] if results.get("metadatas") else {},
                    "distance": results["distances"][0][i] if results.get("distances") else 0.0,
                })

        return formatted

    async def delete_document(self, doc_id: str) -> None:
        results = self.collection.get(
            where={"document_id": doc_id},
        )
        if results and results.get("ids"):
            self.collection.delete(ids=results["ids"])
            logger.info(f"Deleted {len(results['ids'])} chunks for document {doc_id}")

    async def get_document_count(self) -> int:
        return self.collection.count()

    async def list_documents(self) -> list[dict[str, Any]]:
        results = self.collection.get()
        doc_ids = set()
        documents = []

        if results and results.get("metadatas"):
            for meta in results["metadatas"]:
                doc_id = meta.get("document_id", "")
                if doc_id and doc_id not in doc_ids:
                    doc_ids.add(doc_id)
                    documents.append({"document_id": doc_id, "metadata": meta})

        return documents

    async def clear(self) -> None:
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"Cleared collection: {self.collection_name}")
