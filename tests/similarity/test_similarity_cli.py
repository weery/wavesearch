from typer.testing import CliRunner

from wavesearch.cli.main import app
from wavesearch.synth import generate_sine, save_wav


def test_similarity_cli_compares_wav_files(tmp_path) -> None:
    first_path = save_wav(
        generate_sine(440, 0.5, sample_rate=8_000), tmp_path / "first.wav"
    )
    second_path = save_wav(
        generate_sine(440, 0.5, sample_rate=8_000, amplitude=0.2),
        tmp_path / "second.wav",
    )

    result = CliRunner().invoke(
        app,
        ["similarity", "compare", str(first_path), str(second_path), "--mode", "exact"],
    )

    assert result.exit_code == 0, result.output
    assert "Exact similarity" in result.output
    assert "score" in result.output
