"""CLI commands for creating and arranging music projects."""

from pathlib import Path

import typer

from wavesearch.music import MusicEditor, MusicProject, ProjectStore
from wavesearch.synth import INSTRUMENT_PRESETS, save_wav

music_app = typer.Typer(help="Create, arrange, and render music projects.")
track_app = typer.Typer(help="Manage project tracks.")
note_app = typer.Typer(help="Add generated notes.")
chord_app = typer.Typer(help="Add generated chords.")
scale_app = typer.Typer(help="Add generated scales.")
arpeggio_app = typer.Typer(help="Add generated arpeggios.")
rhythm_app = typer.Typer(help="Add generated percussion patterns.")
clip_app = typer.Typer(help="Arrange and edit clips.")
music_app.add_typer(track_app, name="track")
music_app.add_typer(note_app, name="note")
music_app.add_typer(chord_app, name="chord")
music_app.add_typer(scale_app, name="scale")
music_app.add_typer(arpeggio_app, name="arpeggio")
music_app.add_typer(rhythm_app, name="rhythm")
music_app.add_typer(clip_app, name="clip")


def _store(directory: Path) -> ProjectStore:
    return ProjectStore(directory)


def _load_editor(directory: Path, project_id: str) -> MusicEditor:
    return MusicEditor(_store(directory).load(project_id))


def _parse_note(value: str) -> int | float | str:
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


@music_app.command("create")
def create_project(
    name: str,
    tempo: float = typer.Option(120.0, min=1.0, max=400.0),
    time_signature: str = typer.Option("4/4", help="Meter, for example 4/4 or 3/8"),
    sample_rate: int = typer.Option(44_100, min=8_000, max=192_000),
    directory: Path = typer.Option(
        Path(".wavesearch/music-projects"), envvar="WAVESEARCH_MUSIC_PROJECTS"
    ),
) -> None:
    """Create and persist a new music project."""
    try:
        numerator_text, denominator_text = time_signature.split("/", maxsplit=1)
        meter = (int(numerator_text), int(denominator_text))
    except ValueError as error:
        raise typer.BadParameter(
            "time-signature must be written as numerator/denominator."
        ) from error
    project = MusicProject(
        name=name,
        tempo=tempo,
        time_signature=meter,
        sample_rate=sample_rate,
    )
    _store(directory).save(project)
    typer.echo(project.project_id)


@track_app.command("add")
def add_track(
    project_id: str,
    name: str = typer.Option(..., "--name"),
    instrument: str = typer.Option("piano"),
    volume: float = typer.Option(1.0, min=0.0, max=1.0),
    directory: Path = typer.Option(
        Path(".wavesearch/music-projects"), envvar="WAVESEARCH_MUSIC_PROJECTS"
    ),
) -> None:
    """Add an instrument track to a project."""
    editor = _load_editor(directory, project_id)
    track = editor.add_track(name, instrument, volume)
    _store(directory).save(editor.project)
    typer.echo(track.track_id)


@track_app.command("volume")
def set_track_volume(
    project_id: str,
    track: str = typer.Option(..., "--track"),
    volume: float = typer.Option(..., min=0.0, max=1.0),
    directory: Path = typer.Option(
        Path(".wavesearch/music-projects"), envvar="WAVESEARCH_MUSIC_PROJECTS"
    ),
) -> None:
    """Set a track's linear volume."""
    editor = _load_editor(directory, project_id)
    editor.set_track_volume(track, volume)
    _store(directory).save(editor.project)


@track_app.command("mute")
def set_track_muted(
    project_id: str,
    track: str = typer.Option(..., "--track"),
    muted: bool = typer.Option(True, "--muted/--unmuted"),
    directory: Path = typer.Option(
        Path(".wavesearch/music-projects"), envvar="WAVESEARCH_MUSIC_PROJECTS"
    ),
) -> None:
    """Mute or unmute a track."""
    editor = _load_editor(directory, project_id)
    editor.set_track_muted(track, muted)
    _store(directory).save(editor.project)


@note_app.command("add")
def add_note(
    project_id: str,
    track: str = typer.Option(..., "--track"),
    note: str = typer.Option(..., "--note"),
    duration_beats: float = typer.Option(1.0, min=0.001),
    velocity: float = typer.Option(0.8, min=0.0, max=1.0),
    start_beats: float = typer.Option(0.0, min=0.0),
    directory: Path = typer.Option(
        Path(".wavesearch/music-projects"), envvar="WAVESEARCH_MUSIC_PROJECTS"
    ),
) -> None:
    """Generate a note using the selected track instrument."""
    editor = _load_editor(directory, project_id)
    clip = editor.add_note(
        track,
        _parse_note(note),
        duration_beats,
        velocity,
        start_beats,
    )
    _store(directory).save(editor.project)
    typer.echo(clip.clip_id)


@scale_app.command("add")
def add_scale(
    project_id: str,
    track: str = typer.Option(..., "--track"),
    root_note: str = typer.Option("C4", "--root-note"),
    scale_type: str = typer.Option("major", "--scale-type"),
    note_duration_beats: float = typer.Option(0.25, min=0.001),
    octave_count: int = typer.Option(1, min=1),
    velocity: float = typer.Option(0.8, min=0.0, max=1.0),
    start_beats: float = typer.Option(0.0, min=0.0),
    directory: Path = typer.Option(
        Path(".wavesearch/music-projects"), envvar="WAVESEARCH_MUSIC_PROJECTS"
    ),
) -> None:
    """Generate an ascending scale sequence."""
    editor = _load_editor(directory, project_id)
    clip = editor.add_scale(
        track,
        root_note,
        scale_type,
        note_duration_beats,
        velocity,
        start_beats,
        octave_count,
    )
    _store(directory).save(editor.project)
    typer.echo(clip.clip_id)


@arpeggio_app.command("add")
def add_arpeggio(
    project_id: str,
    track: str = typer.Option(..., "--track"),
    root_note: str = typer.Option("C4", "--root-note"),
    chord_type: str = typer.Option("major", "--chord-type"),
    note_duration_beats: float = typer.Option(0.25, min=0.001),
    direction: str = typer.Option("ascending"),
    velocity: float = typer.Option(0.8, min=0.0, max=1.0),
    start_beats: float = typer.Option(0.0, min=0.0),
    directory: Path = typer.Option(
        Path(".wavesearch/music-projects"), envvar="WAVESEARCH_MUSIC_PROJECTS"
    ),
) -> None:
    """Generate an ascending or descending arpeggio."""
    editor = _load_editor(directory, project_id)
    clip = editor.add_arpeggio(
        track,
        root_note,
        chord_type,
        note_duration_beats,
        velocity,
        start_beats,
        direction,
    )
    _store(directory).save(editor.project)
    typer.echo(clip.clip_id)


@rhythm_app.command("add")
def add_rhythm(
    project_id: str,
    track: str = typer.Option(..., "--track"),
    bars: int = typer.Option(1, min=1),
    start_beats: float = typer.Option(0.0, min=0.0),
    seed: int = 0,
    directory: Path = typer.Option(
        Path(".wavesearch/music-projects"), envvar="WAVESEARCH_MUSIC_PROJECTS"
    ),
) -> None:
    """Generate a seeded rhythm using the project's tempo and meter."""
    editor = _load_editor(directory, project_id)
    clip = editor.add_rhythm(track, bars, start_beats, seed)
    _store(directory).save(editor.project)
    typer.echo(clip.clip_id)


@chord_app.command("add")
def add_chord(
    project_id: str,
    track: str = typer.Option(..., "--track"),
    root_note: str = typer.Option("C4", "--root-note"),
    chord_type: str = typer.Option("major", "--chord-type"),
    duration_beats: float = typer.Option(1.0, min=0.001),
    velocity: float = typer.Option(0.8, min=0.0, max=1.0),
    start_beats: float = typer.Option(0.0, min=0.0),
    directory: Path = typer.Option(
        Path(".wavesearch/music-projects"), envvar="WAVESEARCH_MUSIC_PROJECTS"
    ),
) -> None:
    """Generate a chord and add it to a track."""
    editor = _load_editor(directory, project_id)
    clip = editor.add_chord(
        track,
        root_note,
        chord_type,
        duration_beats,
        velocity,
        start_beats,
    )
    _store(directory).save(editor.project)
    typer.echo(clip.clip_id)


@clip_app.command("move")
def move_clip(
    project_id: str,
    clip_id: str,
    track: str = typer.Option(..., "--track"),
    start_beats: float = typer.Option(..., min=0.0),
    directory: Path = typer.Option(
        Path(".wavesearch/music-projects"), envvar="WAVESEARCH_MUSIC_PROJECTS"
    ),
) -> None:
    """Move a clip to a beat position."""
    editor = _load_editor(directory, project_id)
    editor.move_clip(track, clip_id, start_beats)
    _store(directory).save(editor.project)


@clip_app.command("duplicate")
def duplicate_clip(
    project_id: str,
    clip_id: str,
    track: str = typer.Option(..., "--track"),
    offset_beats: float = typer.Option(0.0),
    directory: Path = typer.Option(
        Path(".wavesearch/music-projects"), envvar="WAVESEARCH_MUSIC_PROJECTS"
    ),
) -> None:
    """Duplicate a clip, optionally offsetting its timeline position."""
    editor = _load_editor(directory, project_id)
    clip = editor.duplicate_clip(track, clip_id, offset_beats)
    _store(directory).save(editor.project)
    typer.echo(clip.clip_id)


@clip_app.command("repeat")
def repeat_clip(
    project_id: str,
    clip_id: str,
    track: str = typer.Option(..., "--track"),
    count: int = typer.Option(1, min=0),
    directory: Path = typer.Option(
        Path(".wavesearch/music-projects"), envvar="WAVESEARCH_MUSIC_PROJECTS"
    ),
) -> None:
    """Repeat a clip the requested number of additional times."""
    editor = _load_editor(directory, project_id)
    clips = editor.repeat_clip(track, clip_id, count)
    _store(directory).save(editor.project)
    for clip in clips:
        typer.echo(clip.clip_id)


@clip_app.command("remove")
def remove_clip(
    project_id: str,
    clip_id: str,
    track: str = typer.Option(..., "--track"),
    directory: Path = typer.Option(
        Path(".wavesearch/music-projects"), envvar="WAVESEARCH_MUSIC_PROJECTS"
    ),
) -> None:
    """Remove a clip from its track."""
    editor = _load_editor(directory, project_id)
    editor.remove_clip(track, clip_id)
    _store(directory).save(editor.project)


@clip_app.command("quantize")
def quantize_clip(
    project_id: str,
    clip_id: str,
    track: str = typer.Option(..., "--track"),
    subdivision: float = typer.Option(0.25, min=0.001),
    directory: Path = typer.Option(
        Path(".wavesearch/music-projects"), envvar="WAVESEARCH_MUSIC_PROJECTS"
    ),
) -> None:
    """Align a clip to the nearest beat-grid subdivision."""
    editor = _load_editor(directory, project_id)
    editor.quantize_clip(track, clip_id, subdivision)
    _store(directory).save(editor.project)


@clip_app.command("edit")
def edit_clip(
    project_id: str,
    clip_id: str,
    track: str = typer.Option(..., "--track"),
    operation: str = typer.Option(
        ...,
        help=(
            "fade-in, fade-out, trim, speed, pitch, reverse, normalize, "
            "low-pass, high-pass"
        ),
    ),
    amount: float | None = None,
    end: float | None = None,
    directory: Path = typer.Option(
        Path(".wavesearch/music-projects"), envvar="WAVESEARCH_MUSIC_PROJECTS"
    ),
) -> None:
    """Apply a basic audio edit to a clip."""
    editor = _load_editor(directory, project_id)
    key = operation.lower()
    if key == "reverse":
        editor.reverse_clip(track, clip_id)
    elif key == "fade-in" and amount is not None:
        editor.fade_clip_in(track, clip_id, amount)
    elif key == "fade-out" and amount is not None:
        editor.fade_clip_out(track, clip_id, amount)
    elif key == "trim" and amount is not None and end is not None:
        editor.trim_clip(track, clip_id, amount, end)
    elif key == "speed" and amount is not None:
        editor.change_clip_playback_rate(track, clip_id, amount)
    elif key == "pitch" and amount is not None:
        editor.transpose_clip(track, clip_id, amount)
    elif key == "normalize":
        editor.normalize_clip(track, clip_id, 1.0 if amount is None else amount)
    elif key == "low-pass" and amount is not None:
        editor.filter_clip(track, clip_id, "low", amount)
    elif key == "high-pass" and amount is not None:
        editor.filter_clip(track, clip_id, "high", amount)
    else:
        raise typer.BadParameter(
            "Invalid operation or missing parameters; see --help for supported edits."
        )
    _store(directory).save(editor.project)


@music_app.command("instruments")
def list_instruments() -> None:
    """List instruments supported by the synth module."""
    typer.echo("sine")
    for instrument in INSTRUMENT_PRESETS:
        typer.echo(instrument)


@music_app.command("meter")
def set_meter(
    project_id: str,
    time_signature: str,
    directory: Path = typer.Option(
        Path(".wavesearch/music-projects"), envvar="WAVESEARCH_MUSIC_PROJECTS"
    ),
) -> None:
    """Set the project's meter, such as 4/4 or 3/8."""
    try:
        numerator_text, denominator_text = time_signature.split("/", maxsplit=1)
        meter = (int(numerator_text), int(denominator_text))
    except ValueError as error:
        raise typer.BadParameter(
            "meter must be written as numerator/denominator."
        ) from error
    editor = _load_editor(directory, project_id)
    editor.project.set_time_signature(meter)
    _store(directory).save(editor.project)


@music_app.command("tracks")
def list_tracks(
    project_id: str,
    directory: Path = typer.Option(
        Path(".wavesearch/music-projects"), envvar="WAVESEARCH_MUSIC_PROJECTS"
    ),
) -> None:
    """List tracks in a project."""
    project = _store(directory).load(project_id)
    for track in project.tracks:
        typer.echo(
            f"{track.track_id}\t{track.name}\t{track.instrument}"
            f"\tclips={len(track.clips)}\tmute={track.muted}"
        )


@music_app.command("tempo")
def set_tempo(
    project_id: str,
    bpm: float,
    directory: Path = typer.Option(
        Path(".wavesearch/music-projects"), envvar="WAVESEARCH_MUSIC_PROJECTS"
    ),
) -> None:
    """Change project tempo."""
    editor = _load_editor(directory, project_id)
    editor.project.set_tempo(bpm)
    _store(directory).save(editor.project)
    typer.echo(f"{editor.project.tempo:g} BPM")


@music_app.command("render")
def render_project(
    project_id: str,
    output: Path = typer.Option(..., "--output", "-o"),
    subtype: str = typer.Option("PCM_16", help="PCM_16, PCM_24, or FLOAT"),
    directory: Path = typer.Option(
        Path(".wavesearch/music-projects"), envvar="WAVESEARCH_MUSIC_PROJECTS"
    ),
) -> None:
    """Render a project to a WAV file."""
    encoding = subtype.upper()
    if encoding not in {"PCM_16", "PCM_24", "FLOAT"}:
        raise typer.BadParameter("subtype must be PCM_16, PCM_24, or FLOAT.")
    audio = _load_editor(directory, project_id).render()
    typer.echo(save_wav(audio, output, subtype=encoding))
