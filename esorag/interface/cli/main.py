"""The ``esorag`` command-line interface.

Thin by design: parse arguments, build the container, run a use case, print
the result. All the real work lives in the application and domain layers.
"""

from __future__ import annotations

from pathlib import Path

import typer

from esorag.config import build_container, default_settings

app = typer.Typer(
    help="A fully-local RAG assistant for esoteric study.",
    no_args_is_help=True,
    add_completion=False,
)


@app.command()
def ingest(
    documents: Path = typer.Argument(
        ...,
        exists=True,
        file_okay=False,
        dir_okay=True,
        help="Directory of source texts to index (PDF, EPUB, txt, md).",
    ),
) -> None:
    """Build the search index from a directory of source texts."""
    container = build_container(default_settings())
    typer.echo(f"Ingesting from {documents} ...")
    result = container.ingest.execute(documents)
    typer.echo(
        f"Indexed {result.chunk_count} chunks from {result.document_count} document(s)."
    )


@app.command()
def ask(
    question: str = typer.Argument(
        ..., help="The question to answer from your library."
    ),
) -> None:
    """Answer a question, grounded in the indexed library, with citations."""
    container = build_container(default_settings())
    answer = container.ask.execute(question)

    typer.echo("")
    typer.echo(answer.text)
    if answer.citations:
        typer.echo("")
        typer.echo("Sources:")
        for index, citation in enumerate(answer.citations, start=1):
            location = f", {citation.location}" if citation.location else ""
            typer.echo(f"  [{index}] {citation.title}{location}")


if __name__ == "__main__":
    app()
