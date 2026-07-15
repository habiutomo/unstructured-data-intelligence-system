"""Tests for the search system (semantic search and vector store)."""

import pytest
from unittest.mock import patch, MagicMock, AsyncMock

from udis.search.semantic_search import SemanticSearch
from udis.search.vector_store import VectorStore
from udis.core.models import DataType, SearchQuery


class TestVectorStore:
    @pytest.fixture
    def mock_chroma(self):
        with patch("udis.search.vector_store.chromadb") as mock_chroma:
            mock_client = MagicMock()
            mock_collection = MagicMock()
            mock_chroma.PersistentClient.return_value = mock_client
            mock_client.get_or_create_collection.return_value = mock_collection
            mock_collection.count.return_value = 0
            mock_collection.query.return_value = {
                "ids": [["id1"]],
                "documents": [["test document"]],
                "metadatas": [{"document_id": "doc1", "filename": "test.txt"}],
                "distances": [[0.2]],
            }
            mock_collection.get.return_value = {
                "ids": [],
                "metadatas": [],
            }
            yield mock_collection

    @pytest.mark.asyncio
    async def test_add_document(self, mock_chroma):
        store = VectorStore()
        count = await store.add_document(
            doc_id="doc1",
            text="Hello world",
            chunks=["Hello", "world"],
            embeddings=[[0.1, 0.2], [0.3, 0.4]],
            metadata={"filename": "test.txt"},
        )
        assert count == 2
        mock_chroma.add.assert_called_once()

    @pytest.mark.asyncio
    async def test_add_empty_chunks(self):
        store = VectorStore()
        count = await store.add_document(
            doc_id="doc1",
            text="",
            chunks=[],
        )
        assert count == 0

    @pytest.mark.asyncio
    async def test_search_by_embedding(self, mock_chroma):
        store = VectorStore()
        results = await store.search(
            query_embedding=[0.1, 0.2],
            top_k=5,
        )
        assert len(results) > 0
        assert results[0]["document"] == "test document"

    @pytest.mark.asyncio
    async def test_search_by_text(self, mock_chroma):
        store = VectorStore()
        results = await store.search(
            query_text="hello",
            top_k=5,
        )
        assert len(results) > 0

    @pytest.mark.asyncio
    async def test_search_no_query_raises(self):
        store = VectorStore()
        with pytest.raises(ValueError):
            await store.search()

    @pytest.mark.asyncio
    async def test_delete_document(self, mock_chroma):
        store = VectorStore()
        await store.delete_document("doc1")
        mock_chroma.get.assert_called_once()
        mock_chroma.delete.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_document_count(self, mock_chroma):
        store = VectorStore()
        count = await store.get_document_count()
        assert count == 0


class TestSemanticSearch:
    @pytest.fixture
    def mock_dependencies(self):
        with patch("udis.search.semantic_search.VectorStore") as mock_vs, \
             patch("udis.search.semantic_search.SentenceTransformer") as mock_st:
            mock_store = MagicMock()
            mock_vs.return_value = mock_store
            mock_store.add_document = AsyncMock(return_value=2)
            mock_store.delete_document = AsyncMock()
            mock_store.get_document_count = AsyncMock(return_value=10)
            mock_store.search = AsyncMock(return_value=[
                {
                    "id": "chunk1",
                    "document": "test document content",
                    "metadata": {
                        "document_id": "doc1",
                        "filename": "test.txt",
                        "data_type": "text",
                    },
                    "distance": 0.2,
                }
            ])
            mock_model = MagicMock()
            mock_st.return_value = mock_model
            mock_model.encode.return_value = [0.1, 0.2, 0.3]
            yield mock_store, mock_model

    @pytest.mark.asyncio
    async def test_index_document(self, mock_dependencies):
        mock_store, mock_model = mock_dependencies
        search = SemanticSearch()
        count = await search.index_document(
            doc_id="doc1",
            text="Hello world",
            chunks=["Hello", "world"],
            metadata={"filename": "test.txt"},
        )
        assert count == 2

    @pytest.mark.asyncio
    async def test_index_empty_chunks(self, mock_dependencies):
        search = SemanticSearch()
        count = await search.index_document(
            doc_id="doc1",
            text="",
            chunks=[],
        )
        assert count == 0

    @pytest.mark.asyncio
    async def test_search(self, mock_dependencies):
        mock_store, _ = mock_dependencies
        search = SemanticSearch()
        query = SearchQuery(query="test", top_k=5)
        response = await search.search(query)
        assert response.total_results > 0
        assert response.query == "test"
        assert response.processing_time_ms > 0

    @pytest.mark.asyncio
    async def test_search_simple(self, mock_dependencies):
        search = SemanticSearch()
        results = await search.search_simple("test query", top_k=5)
        assert len(results) > 0

    @pytest.mark.asyncio
    async def test_delete_document(self, mock_dependencies):
        mock_store, _ = mock_dependencies
        search = SemanticSearch()
        await search.delete_document("doc1")
        mock_store.delete_document.assert_called_once_with("doc1")

    @pytest.mark.asyncio
    async def test_get_stats(self, mock_dependencies):
        mock_store, _ = mock_dependencies
        search = SemanticSearch()
        stats = await search.get_stats()
        assert "total_chunks" in stats
        assert "collection" in stats
