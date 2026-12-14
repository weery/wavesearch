from typer.testing import CliRunner

from wavesearch.cli.main import app as cli_app


def test_cli_status() -> None:
    result = CliRunner().invoke(cli_app)

    assert result.exit_code == 0
    assert "CLI is ready" in result.output
