import socket
import threading
import time
from collections.abc import Iterator

import pytest
import uvicorn
from playwright.sync_api import sync_playwright

from wavesearch.app.main import app

pytestmark = [pytest.mark.integration, pytest.mark.app_integration]


@pytest.fixture(scope="module")
def api_url() -> Iterator[str]:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 10
    while not server.started and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.05)

    if not server.started:
        server.should_exit = True
        thread.join(timeout=5)
        pytest.fail("FastAPI server did not start within 10 seconds.")

    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5)
        assert not thread.is_alive(), "FastAPI server did not shut down cleanly."


def test_health_endpoint_with_playwright(api_url: str) -> None:
    with sync_playwright() as playwright:
        request = playwright.request.new_context()
        try:
            response = request.get(f"{api_url}/health")
            assert response.status == 200
            assert response.json() == {"status": "ok"}
        finally:
            request.dispose()


def test_sine_generation_endpoint_with_playwright(api_url: str) -> None:
    with sync_playwright() as playwright:
        request = playwright.request.new_context()
        try:
            response = request.post(
                f"{api_url}/synth/sine",
                data={
                    "frequency_hz": 440,
                    "duration_seconds": 0.1,
                    "amplitude": 0.5,
                    "sample_rate": 8_000,
                },
            )
            assert response.status == 200
            assert response.headers["content-type"] == "audio/wav"
            assert response.body().startswith(b"RIFF")
            invalid_response = request.post(
                f"{api_url}/synth/instrument-note",
                data={"note": "C8", "sample_rate": 8_000},
            )
            assert invalid_response.status == 422
        finally:
            request.dispose()


def test_instrument_note_endpoint_with_playwright(api_url: str) -> None:
    with sync_playwright() as playwright:
        request = playwright.request.new_context()
        try:
            response = request.post(
                f"{api_url}/synth/instrument-note",
                data={
                    "note": "A4",
                    "instrument": "violin",
                    "duration_seconds": 0.1,
                    "amplitude": 0.5,
                    "sample_rate": 8_000,
                },
            )
            assert response.status == 200
            assert response.headers["content-type"] == "audio/wav"
            assert response.body().startswith(b"RIFF")
        finally:
            request.dispose()


def test_music_project_workflow_with_playwright(api_url: str, tmp_path) -> None:
    with sync_playwright() as playwright:
        request = playwright.request.new_context()
        project_id: str | None = None
        try:
            created = request.post(
                f"{api_url}/api/music/projects",
                data={"name": "integration-song", "tempo": 120, "sample_rate": 8000},
            )
            assert created.status == 201
            project = created.json()
            project_id = project["project_id"]

            updated_project = request.patch(
                f"{api_url}/api/music/projects/{project_id}",
                data={"tempo": 96, "time_signature": [4, 4]},
            )
            assert updated_project.status == 200
            assert updated_project.json()["tempo"] == 96

            listed = request.get(f"{api_url}/api/music/projects")
            assert listed.status == 200
            assert any(item["project_id"] == project_id for item in listed.json())

            track_response = request.post(
                f"{api_url}/api/music/projects/{project_id}/tracks",
                data={"name": "Piano", "instrument": "piano"},
            )
            assert track_response.status == 201
            track_id = track_response.json()["track_id"]
            changed_track = request.patch(
                f"{api_url}/api/music/projects/{project_id}/tracks/{track_id}",
                data={"volume": 0.7, "muted": False, "instrument": "violin"},
            )
            assert changed_track.status == 200
            assert changed_track.json()["instrument"] == "violin"

            chord_response = request.post(
                f"{api_url}/api/music/projects/{project_id}/tracks/{track_id}/chords",
                data={"root_note": "C4", "chord_type": "major"},
            )
            assert chord_response.status == 201

            scale_response = request.post(
                f"{api_url}/api/music/projects/{project_id}/tracks/{track_id}/scales",
                data={"root_note": "C4", "scale_type": "major"},
            )
            assert scale_response.status == 201
            arpeggio_response = request.post(
                f"{api_url}/api/music/projects/{project_id}/tracks/"
                f"{track_id}/arpeggios",
                data={"root_note": "G3", "chord_type": "major"},
            )
            assert arpeggio_response.status == 201

            clip_id: str | None = None
            for index, note in enumerate(("C4", "D4", "E4", "G4")):
                note_response = request.post(
                    f"{api_url}/api/music/projects/{project_id}/tracks/{track_id}/notes",
                    data={
                        "note": note,
                        "duration_beats": 0.5,
                        "velocity": 0.6,
                        "start_beats": index * 0.5,
                    },
                )
                assert note_response.status == 201
                if clip_id is None:
                    clip_id = note_response.json()["clip_id"]

            drum_track = request.post(
                f"{api_url}/api/music/projects/{project_id}/tracks",
                data={"name": "Drums", "instrument": "percussion"},
            )
            assert drum_track.status == 201
            rhythm_response = request.post(
                f"{api_url}/api/music/projects/{project_id}/tracks/"
                f"{drum_track.json()['track_id']}/rhythms",
                data={"bars": 1, "seed": 12},
            )
            assert rhythm_response.status == 201

            loaded = request.get(f"{api_url}/api/music/projects/{project_id}")
            assert loaded.status == 200
            sequence_clips = [
                clip
                for clip in loaded.json()["tracks"][0]["clips"]
                if clip["source_metadata"]["kind"] == "note"
            ]
            assert [clip["start_beats"] for clip in sequence_clips] == [0, 0.5, 1, 1.5]
            assert [clip["source_metadata"]["note"] for clip in sequence_clips] == [
                "C4",
                "D4",
                "E4",
                "G4",
            ]
            assert len(loaded.json()["tracks"][0]["clips"]) == 7

            assert clip_id is not None
            moved = request.patch(
                f"{api_url}/api/music/projects/{project_id}/clips/{clip_id}",
                data={"start_beats": 1},
            )
            assert moved.status == 200
            assert moved.json()["start_beats"] == 1

            repeated = request.post(
                f"{api_url}/api/music/projects/{project_id}/clips/{clip_id}/repeat",
                data={"count": 1},
            )
            assert repeated.status == 201
            assert len(repeated.json()) == 1
            reversed_clip = request.post(
                f"{api_url}/api/music/projects/{project_id}/clips/{clip_id}/operations",
                data={"operation": "reverse"},
            )
            assert reversed_clip.status == 200

            rendered = request.post(f"{api_url}/api/music/projects/{project_id}/render")
            assert rendered.status == 200
            assert rendered.headers["content-type"] == "audio/wav"
            assert rendered.body().startswith(b"RIFF")

            exported = request.post(
                f"{api_url}/api/music/projects/{project_id}/export?subtype=FLOAT"
            )
            assert exported.status == 200
            wav_path = tmp_path / "music-sequence.wav"
            wav_path.write_bytes(exported.body())
            assert wav_path.read_bytes().startswith(b"RIFF")

            deleted_clip = request.delete(
                f"{api_url}/api/music/projects/{project_id}/clips/{clip_id}"
            )
            assert deleted_clip.status == 204
            deleted_track = request.delete(
                f"{api_url}/api/music/projects/{project_id}/tracks/{track_id}"
            )
            assert deleted_track.status == 204
        finally:
            if project_id is not None:
                request.delete(f"{api_url}/api/music/projects/{project_id}")
            request.dispose()
