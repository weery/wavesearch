"""Root Typer application and project subcommand registration."""

import typer

from wavesearch.cli.music import music_app
from wavesearch.cli.similarity import similarity_app
from wavesearch.cli.synth import synth_app

app = typer.Typer(
    help="WaveSearch command-line tools.",
    invoke_without_command=True,
    no_args_is_help=False,
)

app.add_typer(synth_app, name="synth")
app.add_typer(music_app, name="music")
app.add_typer(similarity_app, name="similarity")


@app.callback()
def main(context: typer.Context) -> None:
    """Show the CLI status when no subcommand is selected."""
    if context.invoked_subcommand is None:
        typer.echo("WaveSearch CLI is ready.")
