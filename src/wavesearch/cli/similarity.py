"""CLI commands for in-memory audio similarity comparisons."""

from pathlib import Path

import typer

from wavesearch.similarity import (
    build_example_dataset,
    compare_all,
    compare_dataset,
    compare_exact,
    compare_musical,
    compare_structural,
    format_comparison_report,
)
from wavesearch.synth import read_wav

similarity_app = typer.Typer(help="Compare audio using experimental similarity modes.")


@similarity_app.command("examples")
def compare_examples(
    sample_rate: int = typer.Option(8_000, min=8_000, max=192_000),
    top_n: int = typer.Option(5, min=1),
) -> None:
    """Generate the reproducible in-memory example set and compare every pair."""
    dataset = build_example_dataset(sample_rate)
    typer.echo(
        f"Compared {len(dataset)} in-memory signals "
        f"({len(dataset) * (len(dataset) - 1) // 2} unique pairs)."
    )
    typer.echo(format_comparison_report(compare_dataset(dataset), top_n=top_n))


@similarity_app.command("compare")
def compare_files(
    audio_a: Path,
    audio_b: Path,
    mode: str = typer.Option("all", help="exact, structural, musical, or all"),
) -> None:
    """Compare two WAV files without saving intermediate representations."""
    selected_mode = mode.lower()
    comparisons = {
        "exact": compare_exact,
        "structural": compare_structural,
        "musical": compare_musical,
    }
    if selected_mode == "all":
        results = compare_all(read_wav(audio_a), read_wav(audio_b))
    elif selected_mode in comparisons:
        result = comparisons[selected_mode](read_wav(audio_a), read_wav(audio_b))
        results = {selected_mode: result}
    else:
        raise typer.BadParameter("mode must be exact, structural, musical, or all.")
    typer.echo(
        format_comparison_report({key: [value] for key, value in results.items()})
    )
