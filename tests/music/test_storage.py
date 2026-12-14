import json

import numpy as np
import pytest

from wavesearch.music import MusicEditor, MusicProject
from wavesearch.music.storage import ProjectStore


def test_project_store_round_trips_structure_and_wav_assets(tmp_path) -> None:
    project = MusicProject("saved-song", tempo=96, sample_rate=8_000)
    editor = MusicEditor(project)
    track = editor.add_track("Flute", instrument="flute", volume=0.7)
    editor.add_note(
        track.track_id,
        "A4",
        duration_beats=0.5,
        velocity=0.4,
        start_beats=1,
    )
    store = ProjectStore(tmp_path)

    project_path = store.save(project)
    reopened = store.load(project.project_id)

    assert project_path.is_file()
    assert reopened.name == project.name
    assert reopened.tempo == 96
    assert reopened.time_signature == (4, 4)
    assert reopened.tracks[0].instrument == "flute"
    assert reopened.tracks[0].clips[0].start_beats == 1
    assert reopened.tracks[0].clips[0].source_metadata["note"] == "A4"
    np.testing.assert_allclose(
        reopened.tracks[0].clips[0].audio.samples,
        project.tracks[0].clips[0].audio.samples,
        rtol=1e-6,
        atol=1e-8,
    )
    data = json.loads(project_path.read_text(encoding="utf-8"))
    assert "samples" not in json.dumps(data)
    assert (project_path.parent / data["tracks"][0]["clips"][0]["asset"]).is_file()
    assert store.list_projects() == [
        {"project_id": project.project_id, "name": "saved-song"}
    ]


def test_project_store_rejects_escaping_asset_references(tmp_path) -> None:
    project = MusicProject("unsafe-reference", sample_rate=8_000)
    editor = MusicEditor(project)
    track = editor.add_track("Piano")
    editor.add_note(track.track_id, "A4", 1)
    store = ProjectStore(tmp_path)
    project_path = store.save(project)

    data = json.loads(project_path.read_text(encoding="utf-8"))
    data["tracks"][0]["clips"][0]["asset"] = "assets/../../outside.wav"
    project_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="asset reference"):
        store.load(project.project_id)
