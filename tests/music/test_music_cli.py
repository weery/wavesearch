"""CLI integration coverage for the music editor."""

from typer.testing import CliRunner

from wavesearch.cli.main import app


def test_music_cli_create_add_note_and_render(tmp_path) -> None:
    runner = CliRunner()
    common = ["--directory", str(tmp_path)]

    created = runner.invoke(
        app,
        ["music", "create", "cli-song", "--tempo", "120", *common],
    )
    assert created.exit_code == 0, created.output
    project_id = created.output.strip()

    track_result = runner.invoke(
        app,
        [
            "music",
            "track",
            "add",
            project_id,
            "--name",
            "Piano",
            "--instrument",
            "piano",
            *common,
        ],
    )
    assert track_result.exit_code == 0, track_result.output

    note_result = runner.invoke(
        app,
        [
            "music",
            "note",
            "add",
            project_id,
            "--track",
            "Piano",
            "--note",
            "C4",
            "--duration-beats",
            "1",
            *common,
        ],
    )
    assert note_result.exit_code == 0, note_result.output
    note_id = note_result.output.strip()

    scale_result = runner.invoke(
        app,
        [
            "music",
            "scale",
            "add",
            project_id,
            "--track",
            "Piano",
            "--root-note",
            "C4",
            "--note-duration-beats",
            "0.25",
            *common,
        ],
    )
    assert scale_result.exit_code == 0, scale_result.output

    duplicate_result = runner.invoke(
        app,
        [
            "music",
            "clip",
            "duplicate",
            project_id,
            note_id,
            "--track",
            "Piano",
            "--offset-beats",
            "1",
            *common,
        ],
    )
    assert duplicate_result.exit_code == 0, duplicate_result.output

    mute_result = runner.invoke(
        app,
        ["music", "track", "mute", project_id, "--track", "Piano", *common],
    )
    assert mute_result.exit_code == 0, mute_result.output

    arpeggio_result = runner.invoke(
        app,
        [
            "music",
            "arpeggio",
            "add",
            project_id,
            "--track",
            "Piano",
            "--root-note",
            "G3",
            "--note-duration-beats",
            "0.25",
            *common,
        ],
    )
    assert arpeggio_result.exit_code == 0, arpeggio_result.output

    rhythm_result = runner.invoke(
        app,
        [
            "music",
            "rhythm",
            "add",
            project_id,
            "--track",
            "Piano",
            "--bars",
            "1",
            "--seed",
            "44",
            *common,
        ],
    )
    assert rhythm_result.exit_code == 0, rhythm_result.output

    edit_result = runner.invoke(
        app,
        [
            "music",
            "clip",
            "edit",
            project_id,
            note_id,
            "--track",
            "Piano",
            "--operation",
            "reverse",
            *common,
        ],
    )
    assert edit_result.exit_code == 0, edit_result.output

    instruments = runner.invoke(app, ["music", "instruments"])
    assert instruments.exit_code == 0, instruments.output
    assert "piano" in instruments.output

    output = tmp_path / "song.wav"
    render_result = runner.invoke(
        app,
        ["music", "render", project_id, "--output", str(output), *common],
    )

    assert render_result.exit_code == 0, render_result.output
    assert output.is_file()
