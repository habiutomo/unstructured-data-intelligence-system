"""Tests for the REST API."""

import pytest
from pathlib import Path
from fastapi.testclient import TestClient

from udis.api.main import create_app


@pytest.fixture
def client():
    app = create_app()
    return TestClient(app)


class TestAPIHealth:
    def test_root(self, client):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "running"
        assert "version" in data

    def test_health_check(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "llm_connected" in data
        assert "search_stats" in data


class TestProcessText:
    def test_process_text_success(self, client):
        response = client.post("/process/text?text=Hello+world+test")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "completed"
        assert data["data_type"] == "text"
        assert data["text_content"] == "Hello world test"

    def test_process_text_empty(self, client):
        response = client.post("/process/text?text=")
        assert response.status_code == 400

    def test_process_text_with_filename(self, client):
        response = client.post(
            "/process/text?text=Test+content&filename=custom.txt"
        )
        assert response.status_code == 200
        assert response.json()["filename"] == "custom.txt"


class TestProcessFile:
    def test_process_file_success(self, client, tmp_path):
        test_file = tmp_path / "test.txt"
        test_file.write_text("Test file content for API.")
        with open(test_file, "rb") as f:
            response = client.post(
                "/process/file",
                files={"file": ("test.txt", f, "text/plain")},
            )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "completed"
        assert data["text_content"] == "Test file content for API."

    def test_process_file_with_tags(self, client, tmp_path):
        test_file = tmp_path / "test.txt"
        test_file.write_text("Tagged content.")
        with open(test_file, "rb") as f:
            response = client.post(
                "/process/file?tags=important,test",
                files={"file": ("test.txt", f, "text/plain")},
            )
        assert response.status_code == 200

    def test_process_file_no_filename(self, client):
        response = client.post(
            "/process/file",
            files={"file": ("", b"data")},
        )
        assert response.status_code == 400


class TestSearch:
    def test_search_simple(self, client):
        response = client.get("/search/simple?q=test&top_k=5")
        assert response.status_code == 200
        assert isinstance(response.json(), list)

    def test_search_stats(self, client):
        response = client.get("/search/stats")
        assert response.status_code == 200
        data = response.json()
        assert "total_chunks" in data
        assert "collection" in data


class TestDocumentDelete:
    def test_delete_document(self, client):
        response = client.delete("/documents/nonexistent_id")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "deleted"


class TestLLMEndpoints:
    def test_list_models(self, client):
        response = client.get("/llm/models")
        assert response.status_code == 200
        assert isinstance(response.json(), list)


class TestBatchProcess:
    def test_batch_empty(self, client):
        response = client.post(
            "/process/batch",
            json={"file_paths": [], "directory_path": ""},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total_files"] == 0
