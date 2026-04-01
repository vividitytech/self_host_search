"""Command-line interface."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

console = Console()


@click.group()
def cli():
    """Self-hosted hybrid search — Qdrant + Quickwit + Ollama."""
    pass


# ── Startup / health ───────────────────────────────────────────────────────────

@cli.command()
def startup():
    """Initialise indexes and load schema (run once after docker-compose up)."""
    async def _run():
        from .search_system import SearchSystem
        system = SearchSystem()
        await system.startup()
        console.print("[green]✓ Indexes ready[/]")
        s = await system.stats()
        for k, v in s.items():
            console.print(f"  {k}: {v}")
    asyncio.run(_run())


# ── Ingest ────────────────────────────────────────────────────────────────────

@cli.command()
@click.argument("docs_dir", type=click.Path(exists=True))
@click.option("--tenant", default="default", show_default=True)
@click.option("--full", is_flag=True, help="Full re-index (ignore fingerprints)")
def ingest(docs_dir, tenant, full):
    """Index documents from a directory."""
    async def _run():
        from .search_system import SearchSystem
        system = SearchSystem()
        await system.startup([tenant])
        result = await system.ingest_documents(Path(docs_dir), tenant, incremental=not full)
        console.print(f"[green]{result.summary()}[/]")
        for e in result.errors:
            console.print(f"  [red]Error:[/] {e}")
    asyncio.run(_run())


@cli.command("ingest-db")
@click.argument("table")
@click.option("--tenant", default="default", show_default=True)
def ingest_db(table, tenant):
    """Sync a DB table into the search indexes."""
    async def _run():
        from .search_system import SearchSystem
        system = SearchSystem()
        await system.startup([tenant])
        n = await system.sync_db_table(table, tenant)
        console.print(f"[green]✓ Synced {n} rows from '{table}'[/]")
    asyncio.run(_run())


@cli.command()
@click.argument("docs_dir", type=click.Path(exists=True))
@click.option("--tenant", default="default", show_default=True)
@click.option("--interval", default=30.0, show_default=True)
def watch(docs_dir, tenant, interval):
    """Watch a directory for changes and re-index incrementally."""
    async def _run():
        from .search_system import SearchSystem
        system = SearchSystem()
        await system.startup([tenant])
        try:
            await system.watch_documents(Path(docs_dir), tenant, interval)
        except KeyboardInterrupt:
            console.print("[yellow]Watch stopped.[/]")
    asyncio.run(_run())


# ── Search ────────────────────────────────────────────────────────────────────

@cli.command()
@click.argument("query")
@click.option("--tenant", default="default", show_default=True)
@click.option("--top-k", default=5, show_default=True)
def search(query, tenant, top_k):
    """Run a hybrid search query (no generation)."""
    async def _run():
        from .search_system import SearchSystem
        system = SearchSystem()
        await system.startup([tenant])
        rewritten, results, sql = await system.search(query, tenant, top_k)
        console.print(f"\n[bold]Query:[/] {query}")
        if rewritten != query:
            console.print(f"[dim]Rewritten:[/] {rewritten}")

        if results:
            t = Table(show_lines=True)
            t.add_column("#", width=3)
            t.add_column("Score", width=7)
            t.add_column("Type", width=10)
            t.add_column("Source", width=25)
            t.add_column("Preview")
            for i, r in enumerate(results, 1):
                t.add_row(str(i), f"{r.final_score:.3f}", r.chunk.source_type.value,
                          r.chunk.source_id[-25:], r.chunk.text[:80] + "…")
            console.print(t)

        if sql and sql.rows:
            console.print(f"\n[bold]SQL:[/] {sql.sql}")
            console.print(f"[dim]{sql.explanation}[/]")
            for row in sql.rows[:5]:
                console.print(f"  {row}")
    asyncio.run(_run())


# ── Chat ──────────────────────────────────────────────────────────────────────

@cli.command()
@click.option("--tenant", default="default", show_default=True)
@click.option("--no-stream", is_flag=True)
def chat(tenant, no_stream):
    """Start an interactive multi-turn chat session."""
    async def _run():
        from .search_system import SearchSystem
        system = SearchSystem()
        await system.startup([tenant])
        console.print(f"[bold]Hybrid Search Chat[/] [dim](tenant: {tenant})[/]")
        console.print("[dim]Commands: /reset  /stats  /quit[/]\n")

        while True:
            try:
                query = console.input("[bold cyan]You:[/] ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not query:
                continue
            if query == "/quit":
                break
            if query == "/reset":
                system.reset_history(tenant)
                console.print("[green]History cleared.[/]")
                continue
            if query == "/stats":
                s = await system.stats(tenant)
                for k, v in s.items():
                    console.print(f"  {k}: {v}")
                continue

            console.print("\n[bold green]Assistant:[/]")
            try:
                if no_stream:
                    resp = await system.chat(query, tenant)
                    console.print(resp.answer)
                    if resp.sql_result and resp.sql_result.rows:
                        console.print(f"\n[dim]SQL returned {len(resp.sql_result.rows)} rows[/]")
                else:
                    full = []
                    async for chunk in await system.chat(query, tenant, stream=True):
                        print(chunk, end="", flush=True)
                        full.append(chunk)
                    print()
                    await system.record_turn(query, "".join(full), tenant)
            except Exception as e:
                console.print(f"[red]Error: {e}[/]")
            print()

    asyncio.run(_run())


# ── API server ────────────────────────────────────────────────────────────────

@cli.command()
@click.option("--host", default="0.0.0.0", show_default=True)
@click.option("--port", default=8000, show_default=True)
def serve(host, port):
    """Start the FastAPI REST server."""
    from .api.server import serve as _serve
    console.print(f"[bold blue]API server starting at http://{host}:{port}[/]")
    _serve(host=host, port=port)


if __name__ == "__main__":
    cli()
