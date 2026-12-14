"""FastAPI routes for the shared music editor."""

from __future__ import annotations

import os
from io import BytesIO
from typing import Any, Literal

import soundfile as sf
from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, Field

from wavesearch.music import Clip, MusicEditor, MusicProject, ProjectStore, Track

router = APIRouter(prefix="/api/music", tags=["music"])


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    tempo: float = Field(default=120, gt=0, le=400)
    time_signature: tuple[int, int] = (4, 4)
    sample_rate: int = Field(default=44_100, ge=8_000, le=192_000)


class ProjectUpdate(BaseModel):
    tempo: float | None = Field(default=None, gt=0, le=400)
    time_signature: tuple[int, int] | None = None


class TrackCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    instrument: str = Field(default="piano", min_length=1, max_length=40)
    volume: float = Field(default=1.0, ge=0, le=1)


class TrackUpdate(BaseModel):
    instrument: str | None = Field(default=None, min_length=1, max_length=40)
    volume: float | None = Field(default=None, ge=0, le=1)
    muted: bool | None = None


class NoteCreate(BaseModel):
    note: int | float | str
    duration_beats: float = Field(default=1.0, gt=0, le=128)
    velocity: float = Field(default=0.8, ge=0, le=1)
    start_beats: float = Field(default=0.0, ge=0, le=4096)
    instrument: str | None = None


class ScaleCreate(BaseModel):
    root_note: int | str = "C4"
    scale_type: str = "major"
    note_duration_beats: float = Field(default=0.25, gt=0, le=32)
    velocity: float = Field(default=0.8, ge=0, le=1)
    start_beats: float = Field(default=0, ge=0, le=4096)
    octave_count: int = Field(default=1, ge=1, le=8)


class ArpeggioCreate(BaseModel):
    root_note: int | str = "C4"
    chord_type: str = "major"
    note_duration_beats: float = Field(default=0.25, gt=0, le=32)
    direction: Literal["ascending", "descending"] = "ascending"
    velocity: float = Field(default=0.8, ge=0, le=1)
    start_beats: float = Field(default=0, ge=0, le=4096)


class RhythmCreate(BaseModel):
    bars: int = Field(default=1, ge=1, le=128)
    start_beats: float = Field(default=0, ge=0, le=4096)
    seed: int | None = 0


class ChordCreate(BaseModel):
    root_note: int | str = "C4"
    chord_type: str = "major"
    duration_beats: float = Field(default=1.0, gt=0, le=128)
    velocity: float = Field(default=0.8, ge=0, le=1)
    start_beats: float = Field(default=0.0, ge=0, le=4096)


class ClipUpdate(BaseModel):
    start_beats: float | None = Field(default=None, ge=0, le=4096)
    volume: float | None = Field(default=None, ge=0, le=1)


class ClipRepeat(BaseModel):
    count: int = Field(default=1, ge=0, le=256)


class ClipOperation(BaseModel):
    operation: Literal[
        "fade-in",
        "fade-out",
        "trim",
        "speed",
        "pitch",
        "reverse",
        "normalize",
        "low-pass",
        "high-pass",
    ]
    amount: float | None = None
    end: float | None = None


class ClipView(BaseModel):
    clip_id: str
    start_beats: float
    duration_seconds: float
    volume: float
    source_metadata: dict[str, Any]


class TrackView(BaseModel):
    track_id: str
    name: str
    instrument: str
    volume: float
    muted: bool
    clips: list[ClipView]


class ProjectView(BaseModel):
    project_id: str
    name: str
    tempo: float
    time_signature: tuple[int, int]
    sample_rate: int
    total_duration_seconds: float
    tracks: list[TrackView]


class ProjectSummary(BaseModel):
    project_id: str
    name: str


def get_project_store() -> ProjectStore:
    """Resolve the persistence root for this API request."""
    root = os.environ.get("WAVESEARCH_MUSIC_PROJECTS", ".wavesearch/music-projects")
    return ProjectStore(root)


def _view(project: MusicProject) -> ProjectView:
    return ProjectView(
        project_id=project.project_id,
        name=project.name,
        tempo=project.tempo,
        time_signature=project.time_signature,
        sample_rate=project.sample_rate,
        total_duration_seconds=project.total_duration_seconds,
        tracks=[
            TrackView(
                track_id=track.track_id,
                name=track.name,
                instrument=track.instrument,
                volume=track.volume,
                muted=track.muted,
                clips=[
                    ClipView(
                        clip_id=clip.clip_id,
                        start_beats=clip.start_beats,
                        duration_seconds=clip.duration_seconds,
                        volume=clip.volume,
                        source_metadata=clip.source_metadata,
                    )
                    for clip in track.clips
                ],
            )
            for track in project.tracks
        ],
    )


def _load_editor(store: ProjectStore, project_id: str) -> MusicEditor:
    try:
        return MusicEditor(store.load(project_id))
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


def _find_clip(editor: MusicEditor, clip_id: str) -> tuple[Track, Clip]:
    for track in editor.project.tracks:
        for clip in track.clips:
            if clip.clip_id == clip_id:
                return track, clip
    raise HTTPException(status_code=404, detail=f"No clip with ID {clip_id!r}.")


def _wav_response(editor: MusicEditor, subtype: str = "PCM_16") -> Response:
    if subtype not in {"PCM_16", "PCM_24", "FLOAT"}:
        raise HTTPException(
            status_code=422, detail="subtype must be PCM_16, PCM_24, or FLOAT."
        )
    try:
        audio = editor.render()
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    buffer = BytesIO()
    sf.write(
        buffer,
        audio.samples,
        audio.sample_rate,
        format="WAV",
        subtype=subtype,
    )
    return Response(content=buffer.getvalue(), media_type="audio/wav")


@router.post(
    "/projects",
    response_model=ProjectView,
    status_code=status.HTTP_201_CREATED,
)
def create_project(
    request: ProjectCreate,
    store: ProjectStore = Depends(get_project_store),
) -> ProjectView:
    """Create and persist a music project."""
    try:
        project = MusicProject(
            name=request.name,
            tempo=request.tempo,
            time_signature=request.time_signature,
            sample_rate=request.sample_rate,
        )
        store.save(project)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return _view(project)


@router.get("/projects", response_model=list[ProjectSummary])
def list_projects(
    store: ProjectStore = Depends(get_project_store),
) -> list[ProjectSummary]:
    """List saved music projects."""
    return [ProjectSummary(**item) for item in store.list_projects()]


@router.get("/projects/{project_id}", response_model=ProjectView)
def get_project(
    project_id: str,
    store: ProjectStore = Depends(get_project_store),
) -> ProjectView:
    """Load project structure and clips."""
    try:
        return _view(store.load(project_id))
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.patch("/projects/{project_id}", response_model=ProjectView)
def update_project(
    project_id: str,
    request: ProjectUpdate,
    store: ProjectStore = Depends(get_project_store),
) -> ProjectView:
    """Update project tempo or time signature."""
    editor = _load_editor(store, project_id)
    try:
        if request.tempo is not None:
            editor.project.set_tempo(request.tempo)
        if request.time_signature is not None:
            editor.project.set_time_signature(request.time_signature)
        store.save(editor.project)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return _view(editor.project)


@router.delete("/projects/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project(
    project_id: str,
    store: ProjectStore = Depends(get_project_store),
) -> None:
    """Delete a project and all its audio assets."""
    try:
        store.delete(project_id)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post(
    "/projects/{project_id}/tracks",
    response_model=TrackView,
    status_code=status.HTTP_201_CREATED,
)
def add_track(
    project_id: str,
    request: TrackCreate,
    store: ProjectStore = Depends(get_project_store),
) -> TrackView:
    """Add a track to a project."""
    editor = _load_editor(store, project_id)
    try:
        track = editor.add_track(request.name, request.instrument, request.volume)
        store.save(editor.project)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return TrackView(
        track_id=track.track_id,
        name=track.name,
        instrument=track.instrument,
        volume=track.volume,
        muted=track.muted,
        clips=[],
    )


@router.delete(
    "/projects/{project_id}/tracks/{track_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_track(
    project_id: str,
    track_id: str,
    store: ProjectStore = Depends(get_project_store),
) -> None:
    """Delete a track and its clips."""
    editor = _load_editor(store, project_id)
    try:
        editor.project.remove_track(track_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    store.save(editor.project)


@router.patch(
    "/projects/{project_id}/tracks/{track_id}",
    response_model=TrackView,
)
def update_track(
    project_id: str,
    track_id: str,
    request: TrackUpdate,
    store: ProjectStore = Depends(get_project_store),
) -> TrackView:
    """Update a track instrument, volume, or mute state."""
    editor = _load_editor(store, project_id)
    try:
        track = editor.project.get_track(track_id)
        if request.instrument is not None:
            editor.set_track_instrument(track_id, request.instrument)
        if request.volume is not None:
            editor.set_track_volume(track_id, request.volume)
        if request.muted is not None:
            editor.set_track_muted(track_id, request.muted)
        store.save(editor.project)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return TrackView(
        track_id=track.track_id,
        name=track.name,
        instrument=track.instrument,
        volume=track.volume,
        muted=track.muted,
        clips=[
            ClipView(
                clip_id=clip.clip_id,
                start_beats=clip.start_beats,
                duration_seconds=clip.duration_seconds,
                volume=clip.volume,
                source_metadata=clip.source_metadata,
            )
            for clip in track.clips
        ],
    )


@router.post(
    "/projects/{project_id}/tracks/{track_id}/notes",
    response_model=ClipView,
    status_code=status.HTTP_201_CREATED,
)
def add_note(
    project_id: str,
    track_id: str,
    request: NoteCreate,
    store: ProjectStore = Depends(get_project_store),
) -> ClipView:
    """Generate a synth-backed note and add it as a clip."""
    editor = _load_editor(store, project_id)
    try:
        clip = editor.add_note(
            track_id,
            request.note,
            request.duration_beats,
            request.velocity,
            request.start_beats,
            request.instrument,
        )
        store.save(editor.project)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return ClipView(
        clip_id=clip.clip_id,
        start_beats=clip.start_beats,
        duration_seconds=clip.duration_seconds,
        volume=clip.volume,
        source_metadata=clip.source_metadata,
    )


@router.post(
    "/projects/{project_id}/tracks/{track_id}/chords",
    response_model=ClipView,
    status_code=status.HTTP_201_CREATED,
)
def add_chord(
    project_id: str,
    track_id: str,
    request: ChordCreate,
    store: ProjectStore = Depends(get_project_store),
) -> ClipView:
    """Generate a synth-backed chord and add it as a clip."""
    editor = _load_editor(store, project_id)
    try:
        clip = editor.add_chord(
            track_id,
            request.root_note,
            request.chord_type,
            request.duration_beats,
            request.velocity,
            request.start_beats,
        )
        store.save(editor.project)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return ClipView(
        clip_id=clip.clip_id,
        start_beats=clip.start_beats,
        duration_seconds=clip.duration_seconds,
        volume=clip.volume,
        source_metadata=clip.source_metadata,
    )


@router.post(
    "/projects/{project_id}/tracks/{track_id}/scales",
    response_model=ClipView,
    status_code=status.HTTP_201_CREATED,
)
def add_scale(
    project_id: str,
    track_id: str,
    request: ScaleCreate,
    store: ProjectStore = Depends(get_project_store),
) -> ClipView:
    """Generate a scale sequence and add it as one clip."""
    editor = _load_editor(store, project_id)
    try:
        clip = editor.add_scale(
            track_id,
            request.root_note,
            request.scale_type,
            request.note_duration_beats,
            request.velocity,
            request.start_beats,
            request.octave_count,
        )
        store.save(editor.project)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return ClipView(
        clip_id=clip.clip_id,
        start_beats=clip.start_beats,
        duration_seconds=clip.duration_seconds,
        volume=clip.volume,
        source_metadata=clip.source_metadata,
    )


@router.post(
    "/projects/{project_id}/tracks/{track_id}/arpeggios",
    response_model=ClipView,
    status_code=status.HTTP_201_CREATED,
)
def add_arpeggio(
    project_id: str,
    track_id: str,
    request: ArpeggioCreate,
    store: ProjectStore = Depends(get_project_store),
) -> ClipView:
    """Generate an arpeggio sequence and add it as one clip."""
    editor = _load_editor(store, project_id)
    try:
        clip = editor.add_arpeggio(
            track_id,
            request.root_note,
            request.chord_type,
            request.note_duration_beats,
            request.velocity,
            request.start_beats,
            request.direction,
        )
        store.save(editor.project)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return ClipView(
        clip_id=clip.clip_id,
        start_beats=clip.start_beats,
        duration_seconds=clip.duration_seconds,
        volume=clip.volume,
        source_metadata=clip.source_metadata,
    )


@router.post(
    "/projects/{project_id}/tracks/{track_id}/rhythms",
    response_model=ClipView,
    status_code=status.HTTP_201_CREATED,
)
def add_rhythm(
    project_id: str,
    track_id: str,
    request: RhythmCreate,
    store: ProjectStore = Depends(get_project_store),
) -> ClipView:
    """Generate a seeded percussion pattern and add it as a clip."""
    editor = _load_editor(store, project_id)
    try:
        clip = editor.add_rhythm(
            track_id, request.bars, request.start_beats, request.seed
        )
        store.save(editor.project)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return ClipView(
        clip_id=clip.clip_id,
        start_beats=clip.start_beats,
        duration_seconds=clip.duration_seconds,
        volume=clip.volume,
        source_metadata=clip.source_metadata,
    )


@router.patch("/projects/{project_id}/clips/{clip_id}", response_model=ClipView)
def update_clip(
    project_id: str,
    clip_id: str,
    request: ClipUpdate,
    store: ProjectStore = Depends(get_project_store),
) -> ClipView:
    """Move a clip and/or update its volume."""
    editor = _load_editor(store, project_id)
    found_track, _ = _find_clip(editor, clip_id)
    try:
        if request.start_beats is not None:
            editor.move_clip(found_track.track_id, clip_id, request.start_beats)
        if request.volume is not None:
            editor.set_clip_volume(found_track.track_id, clip_id, request.volume)
        store.save(editor.project)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    clip = found_track.get_clip(clip_id)
    return ClipView(
        clip_id=clip.clip_id,
        start_beats=clip.start_beats,
        duration_seconds=clip.duration_seconds,
        volume=clip.volume,
        source_metadata=clip.source_metadata,
    )


@router.post(
    "/projects/{project_id}/clips/{clip_id}/repeat",
    response_model=list[ClipView],
    status_code=status.HTTP_201_CREATED,
)
def repeat_clip(
    project_id: str,
    clip_id: str,
    request: ClipRepeat,
    store: ProjectStore = Depends(get_project_store),
) -> list[ClipView]:
    """Repeat a clip the requested number of additional times."""
    editor = _load_editor(store, project_id)
    track, _ = _find_clip(editor, clip_id)
    try:
        clips = editor.repeat_clip(track.track_id, clip_id, request.count)
        store.save(editor.project)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return [
        ClipView(
            clip_id=clip.clip_id,
            start_beats=clip.start_beats,
            duration_seconds=clip.duration_seconds,
            volume=clip.volume,
            source_metadata=clip.source_metadata,
        )
        for clip in clips
    ]


@router.post(
    "/projects/{project_id}/clips/{clip_id}/operations", response_model=ClipView
)
def edit_clip(
    project_id: str,
    clip_id: str,
    request: ClipOperation,
    store: ProjectStore = Depends(get_project_store),
) -> ClipView:
    """Apply one supported audio edit to a clip."""
    editor = _load_editor(store, project_id)
    track, _ = _find_clip(editor, clip_id)
    try:
        operation = request.operation
        amount = request.amount
        if amount is None:
            if operation != "reverse":
                raise HTTPException(
                    status_code=422,
                    detail="amount is required for this operation.",
                )
            amount = 0.0
        if operation == "fade-in":
            clip = editor.fade_clip_in(track.track_id, clip_id, amount)
        elif operation == "fade-out":
            clip = editor.fade_clip_out(track.track_id, clip_id, amount)
        elif operation == "trim":
            if request.amount is None or request.end is None:
                raise HTTPException(
                    status_code=422, detail="trim requires amount=start and end."
                )
            clip = editor.trim_clip(track.track_id, clip_id, amount, request.end)
        elif operation == "speed":
            clip = editor.change_clip_playback_rate(track.track_id, clip_id, amount)
        elif operation == "pitch":
            clip = editor.transpose_clip(track.track_id, clip_id, amount)
        elif operation == "reverse":
            clip = editor.reverse_clip(track.track_id, clip_id)
        elif operation == "normalize":
            clip = editor.normalize_clip(track.track_id, clip_id, amount)
        else:
            clip = editor.filter_clip(
                track.track_id,
                clip_id,
                "low" if operation == "low-pass" else "high",
                amount,
            )
        store.save(editor.project)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return ClipView(
        clip_id=clip.clip_id,
        start_beats=clip.start_beats,
        duration_seconds=clip.duration_seconds,
        volume=clip.volume,
        source_metadata=clip.source_metadata,
    )


@router.delete(
    "/projects/{project_id}/clips/{clip_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_clip(
    project_id: str,
    clip_id: str,
    store: ProjectStore = Depends(get_project_store),
) -> None:
    """Delete a clip from its owning track."""
    editor = _load_editor(store, project_id)
    track, _ = _find_clip(editor, clip_id)
    editor.remove_clip(track.track_id, clip_id)
    store.save(editor.project)


@router.post("/projects/{project_id}/render", response_class=Response)
def render_project(
    project_id: str,
    store: ProjectStore = Depends(get_project_store),
) -> Response:
    """Render a saved project to a PCM-16 WAV response."""
    return _wav_response(_load_editor(store, project_id))


@router.post("/projects/{project_id}/export", response_class=Response)
def export_project(
    project_id: str,
    subtype: str = "PCM_16",
    store: ProjectStore = Depends(get_project_store),
) -> Response:
    """Export a saved project as WAV using a selected encoding."""
    return _wav_response(_load_editor(store, project_id), subtype.upper())
