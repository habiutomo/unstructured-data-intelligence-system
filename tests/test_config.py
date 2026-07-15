"""Tests for configuration loading."""

import pytest
from pathlib import Path

from udis.core.config import Settings, get_settings, load_yaml_config, ensure_directories


class TestConfig:
    def test_settings_defaults(self):
        settings = Settings()
        assert settings.app.name != ""
        assert settings.app.port == 8000
        assert settings.llm.base_url != ""
        assert settings.llm.model != ""

    def test_load_yaml_config(self, tmp_path):
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(
            "app:\n  name: Test App\n  port: 9000\n"
        )
        result = load_yaml_config(config_file)
        assert result["app"]["name"] == "Test App"
        assert result["app"]["port"] == 9000

    def test_load_yaml_missing(self, tmp_path):
        result = load_yaml_config(tmp_path / "nonexistent.yaml")
        assert result == {}

    def test_ensure_directories(self, tmp_path):
        settings = Settings()
        original_upload = settings.storage.upload_dir
        settings.storage.upload_dir = tmp_path / "uploads"
        settings.storage.processed_dir = tmp_path / "processed"
        settings.storage.chroma_dir = tmp_path / "chroma"
        settings.storage.temp_dir = tmp_path / "temp"

        ensure_directories()

        assert (tmp_path / "uploads").exists()
        assert (tmp_path / "processed").exists()
        assert (tmp_path / "chroma").exists()
        assert (tmp_path / "temp").exists()

        settings.storage.upload_dir = original_upload

    def test_storage_config_defaults(self):
        settings = Settings()
        assert settings.storage.upload_dir is not None
        assert settings.storage.chroma_dir is not None

    def test_search_config(self):
        settings = Settings()
        assert settings.search.top_k > 0
        assert 0 <= settings.search.similarity_threshold <= 1
