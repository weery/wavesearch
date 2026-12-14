from typer.testing import CliRunner

from wavesearch.cli.main import app


def test_synth_cli_generates_a_sine_wav(tmp_path) -> None:
    output = tmp_path / "cli-tone.wav"
    result = CliRunner().invoke(
        app,
        [
            "synth",
            "sine",
            str(output),
            "--frequency-hz",
            "440",
            "--duration-seconds",
            "0.1",
            "--sample-rate",
            "8000",
        ],
    )

    assert result.exit_code == 0, result.output
    assert output.exists()


def test_synth_cli_generates_instrument_note(tmp_path) -> None:
    output = tmp_path / "flute.wav"
    result = CliRunner().invoke(
        app,
        [
            "synth",
            "instrument-note",
            str(output),
            "--note",
            "A4",
            "--instrument",
            "flute",
            "--duration-seconds",
            "0.1",
            "--sample-rate",
            "8000",
        ],
    )

    assert result.exit_code == 0, result.output
    assert output.exists()


def test_synth_cli_exports_float_wav(tmp_path) -> None:
    source = tmp_path / "source.wav"
    output = tmp_path / "float.wav"
    generate_result = CliRunner().invoke(
        app,
        [
            "synth",
            "sine",
            str(source),
            "--duration-seconds",
            "0.1",
            "--sample-rate",
            "8000",
        ],
    )
    export_result = CliRunner().invoke(
        app,
        ["synth", "export", str(source), str(output), "--subtype", "FLOAT"],
    )

    assert generate_result.exit_code == 0, generate_result.output
    assert export_result.exit_code == 0, export_result.output
    assert output.exists()
