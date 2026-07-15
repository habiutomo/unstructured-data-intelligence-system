"""Tests for the CLI."""

import pytest
from click.testing import CliRunner

from udis.cli.main import main


@pytest.fixture
def runner():
    return CliRunner()


class TestCLI:
    def test_help(self, runner):
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "Unstructured Data Intelligence System" in result.output

    def test_version(self, runner):
        result = runner.invoke(main, ["--version"])
        assert result.exit_code == 0
        assert "1.0.0" in result.output

    def test_process_text(self, runner):
        result = runner.invoke(main, ["process-text", "Hello world test"])
        assert result.exit_code == 0
        assert "Success" in result.output or "Processing" in result.output

    def test_search(self, runner):
        result = runner.invoke(main, ["search", "test query"])
        assert result.exit_code == 0

    def test_batch_no_files(self, runner, tmp_path):
        result = runner.invoke(main, ["batch", str(tmp_path)])
        assert result.exit_code == 0
        assert "No files found" in result.output or "0" in result.output

    def test_process_file(self, runner, tmp_path):
        test_file = tmp_path / "test.txt"
        test_file.write_text("CLI test content.")
        result = runner.invoke(main, ["process", str(test_file)])
        assert result.exit_code == 0
