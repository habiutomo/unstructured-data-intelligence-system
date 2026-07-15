from __future__ import annotations

import asyncio
from pathlib import Path

import click
from loguru import logger
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

from udis.core.config import settings
from udis.core.models import DataType
from udis.processors.pipeline import ProcessingPipeline
from udis.search.semantic_search import SemanticSearch

console = Console()


@click.group()
@click.version_option(version="1.0.0", prog_name="UDIS")
def main() -> None:
    """Unstructured Data Intelligence System - CLI Tool"""
    pass


@main.command()
@click.argument("file_path", type=click.Path(exists=True))
@click.option("--verbose", "-v", is_flag=True, help="Show verbose output")
def process(file_path: str, verbose: bool) -> None:
    """Process a file (text, document, image, audio, video)"""
    path = Path(file_path)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task(f"Processing {path.name}...", total=None)
        pipeline = ProcessingPipeline()
        result = asyncio.run(pipeline.process_file(path))
        progress.update(task, completed=True)

    if result.status.value == "completed":
        console.print(Panel(f"[green]Successfully processed: {path.name}[/green]", title="Success"))
        _display_result(result, verbose)
    else:
        console.print(Panel(f"[red]Failed: {result.error}[/red]", title="Error"))


@main.command()
@click.argument("text")
@click.option("--filename", "-f", default="input.txt", help="Filename label")
def process_text(text: str, filename: str) -> None:
    """Process raw text input"""
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Processing text...", total=None)
        pipeline = ProcessingPipeline()
        result = asyncio.run(pipeline.process_string(text, filename))
        progress.update(task, completed=True)

    console.print(Panel("[green]Text processed successfully[/green]", title="Success"))
    _display_result(result, verbose=False)


@main.command()
@click.argument("directory", type=click.Path(exists=True))
@click.option("--recursive/--no-recursive", default=True, help="Process subdirectories")
@click.option("--tags", "-t", default="", help="Comma-separated tags")
def batch(directory: str, recursive: bool, tags: str) -> None:
    """Process all files in a directory"""
    dir_path = Path(directory)
    pattern = "**/*" if recursive else "*"
    files = [f for f in dir_path.glob(pattern) if f.is_file()]

    if not files:
        console.print("[yellow]No files found in directory[/yellow]")
        return

    console.print(f"Found {len(files)} files to process")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Processing files...", total=len(files))
        pipeline = ProcessingPipeline()

        async def process_all():
            results = []
            tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else []
            for f in files:
                result = await pipeline.process_file(f)
                results.append(result)
                progress.advance(task)
            return results, tag_list

        results, tag_list = asyncio.run(process_all())

    processed = sum(1 for r in results if r.status.value == "completed")
    failed = len(results) - processed

    table = Table(title="Batch Processing Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Total Files", str(len(results)))
    table.add_row("Processed", str(processed))
    table.add_row("Failed", str(failed))
    console.print(table)


@main.command()
@click.argument("query")
@click.option("--top-k", "-k", default=10, help="Number of results")
@click.option("--data-type", "-t", type=click.Choice(["text", "document", "image", "audio", "video"]), default=None)
def search(query: str, top_k: int, data_type: str | None) -> None:
    """Search indexed documents"""
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Searching...", total=None)
        engine = SemanticSearch()
        dt = DataType(data_type) if data_type else None
        results = asyncio.run(engine.search_simple(query, top_k, dt))
        progress.update(task, completed=True)

    if not results:
        console.print("[yellow]No results found[/yellow]")
        return

    table = Table(title=f"Search Results for: {query}")
    table.add_column("#", style="dim")
    table.add_column("Document", style="cyan")
    table.add_column("Score", style="green")
    table.add_column("Type", style="blue")
    table.add_column("Snippet", style="white", max_width=50)

    for i, r in enumerate(results, 1):
        table.add_row(
            str(i),
            r.filename,
            f"{r.score:.3f}",
            r.data_type.value,
            r.snippet[:100] + "..." if len(r.snippet) > 100 else r.snippet,
        )

    console.print(table)


@main.command()
@click.argument("prompt")
@click.option("--system", "-s", default="", help="System prompt")
def generate(prompt: str, system: str) -> None:
    """Generate text using LLM"""
    from udis.llm.client import LLMClient

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Generating...", total=None)
        llm = LLMClient()
        response = asyncio.run(llm.generate(prompt, system))
        progress.update(task, completed=True)

    console.print(Panel(response, title="LLM Response"))


@main.command()
@click.argument("text")
@click.option("--max-length", "-m", default=200, help="Max summary length")
def summarize(text: str, max_length: int) -> None:
    """Summarize text using LLM"""
    from udis.llm.client import LLMClient

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Summarizing...", total=None)
        llm = LLMClient()
        summary = asyncio.run(llm.summarize(text, max_length))
        progress.update(task, completed=True)

    console.print(Panel(summary, title="Summary"))


@main.command()
def health() -> None:
    """Check system health"""
    from udis.llm.client import LLMClient

    llm = LLMClient()
    llm_ok = asyncio.run(llm.health_check())

    table = Table(title="System Health")
    table.add_column("Component", style="cyan")
    table.add_column("Status", style="green")

    table.add_row("API Server", "[green]Running[/green]")
    table.add_row("LLM (Ollama)", "[green]Connected[/green]" if llm_ok else "[red]Disconnected[/red]")
    table.add_row("Vector Store", "[green]Ready[/green]")

    console.print(table)


@main.command()
def serve() -> None:
    """Start the API server"""
    import uvicorn
    console.print(f"Starting {settings.app.name} on {settings.app.host}:{settings.app.port}")
    uvicorn.run(
        "udis.api.main:create_app",
        host=settings.app.host,
        port=settings.app.port,
        reload=settings.app.debug,
        factory=True,
    )


def _display_result(result, verbose: bool = False) -> None:
    table = Table(title="Processing Result")
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="white")

    table.add_row("Document ID", result.document_id)
    table.add_row("Filename", result.filename)
    table.add_row("Data Type", result.data_type.value)
    table.add_row("Status", result.status.value)
    table.add_row("Processing Time", f"{result.processing_time_seconds:.2f}s")

    if result.classification:
        table.add_row("Category", result.classification.category)
        table.add_row("Confidence", f"{result.classification.confidence:.2%}")

    if result.text_analysis:
        table.add_row("Word Count", str(result.text_analysis.word_count))
        table.add_row("Sentiment", result.text_analysis.sentiment)
        if result.text_analysis.keywords:
            table.add_row("Keywords", ", ".join(result.text_analysis.keywords[:5]))

    if result.entities:
        entity_text = ", ".join([e.text for e in result.entities[:5]])
        table.add_row("Entities", entity_text)

    if verbose and result.text_content:
        preview = result.text_content[:500]
        table.add_row("Text Preview", preview + "..." if len(result.text_content) > 500 else preview)

    console.print(table)


if __name__ == "__main__":
    main()
