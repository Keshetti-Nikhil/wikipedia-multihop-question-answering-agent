"""Typer CLI: ``wmq info`` and ``wmq bench``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import typer
from rich.console import Console
from rich.table import Table

from wmq.runner import run
from wmq.types import DataSpec

app = typer.Typer(add_completion=False, help="Wikipedia multi-hop QA agent bench.")
console = Console()


@app.command()
def info() -> None:
    spec = DataSpec()
    console.print(f"[bold]Questions:[/bold] {spec.n_questions}  Max hops: {spec.max_hops}")
    console.print(f"Per-hop rank1/top3/recall: {spec.p_rank1}/{spec.p_top3}/{spec.p_recall}")


@app.command()
def bench(
    out_dir: Path = typer.Option(Path("runs/latest")),
    n_questions: int = typer.Option(250),
    seed: int = typer.Option(33199),
) -> None:
    spec = DataSpec(n_questions=n_questions, seed=seed)
    summary = run(out_dir, spec)

    table = Table(title=f"Multi-hop QA — {spec.n_questions} questions")
    for col in ("agent", "accuracy", "answered", "hallucination", "chain-valid", "retrievals"):
        table.add_column(col)
    for r in cast("list[dict[str, Any]]", summary["results"]):
        table.add_row(
            r["agent"],
            f"{r['accuracy']:.3f}",
            f"{r['answered_rate']:.3f}",
            f"{r['hallucination_rate']:.3f}",
            f"{r['chain_validity']:.3f}",
            f"{r['avg_retrievals']:.1f}",
        )
    console.print(table)


if __name__ == "__main__":
    app()
