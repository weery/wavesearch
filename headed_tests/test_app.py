from pathlib import Path
from uuid import uuid4

import pytest
from playwright.sync_api import sync_playwright


@pytest.mark.app_headed
def test_headed_swagger_browser_creates_and_reads_project(
    headed_api_url: str,
) -> None:
    results_directory = Path("test_results")
    results_directory.mkdir(exist_ok=True)
    wav_output = results_directory / "app-headed-sequence.wav"
    wav_output.unlink(missing_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=False)
        page = browser.new_page()
        project_id: str | None = None
        try:
            page.goto(f"{headed_api_url}/docs", wait_until="domcontentloaded")
            page.locator(".swagger-ui").wait_for(state="visible", timeout=15_000)
            assert page.title() == "WaveSearch API - Swagger UI"
            page.screenshot(path=str(results_directory / "app-headed-01-docs.png"))
            page.wait_for_timeout(1_000)

            created = page.evaluate(
                """async (name) => {
                    const response = await fetch("/api/music/projects", {
                        method: "POST",
                        headers: {"Content-Type": "application/json"},
                        body: JSON.stringify({
                            name,
                            tempo: 120,
                            sample_rate: 8000
                        })
                    });
                    return {status: response.status, project: await response.json()};
                }""",
                f"headed-browser-{uuid4()}",
            )
            assert created["status"] == 201
            project_id = created["project"]["project_id"]

            track_response = page.evaluate(
                """async (id) => {
                    const response = await fetch(`/api/music/projects/${id}/tracks`, {
                        method: "POST",
                        headers: {"Content-Type": "application/json"},
                        body: JSON.stringify({name: "Lead", instrument: "piano"})
                    });
                    return {status: response.status, track: await response.json()};
                }""",
                project_id,
            )
            assert track_response["status"] == 201
            track_id = track_response["track"]["track_id"]

            for index, note in enumerate(("C4", "D4", "E4", "G4")):
                added = page.evaluate(
                    """async ({projectId, trackId, note, startBeats}) => {
                        const response = await fetch(
                            `/api/music/projects/${projectId}/tracks/${trackId}/notes`,
                            {
                                method: "POST",
                                headers: {"Content-Type": "application/json"},
                                body: JSON.stringify({
                                    note,
                                    duration_beats: 0.5,
                                    velocity: 0.8,
                                    start_beats: startBeats
                                })
                            }
                        );
                        return {status: response.status, clip: await response.json()};
                    }""",
                    {
                        "projectId": project_id,
                        "trackId": track_id,
                        "note": note,
                        "startBeats": index * 0.5,
                    },
                )
                assert added["status"] == 201
                page.wait_for_timeout(750)

            listed = page.evaluate(
                """async () => {
                    const response = await fetch("/api/music/projects");
                    return {status: response.status, projects: await response.json()};
                }"""
            )
            assert listed["status"] == 200
            assert any(
                project["project_id"] == project_id for project in listed["projects"]
            )

            loaded = page.evaluate(
                """async (id) => {
                    const response = await fetch(`/api/music/projects/${id}`);
                    return {status: response.status, project: await response.json()};
                }""",
                project_id,
            )
            assert loaded["status"] == 200
            sequence = loaded["project"]["tracks"][0]["clips"]
            assert [clip["start_beats"] for clip in sequence] == [0, 0.5, 1, 1.5]
            page.screenshot(path=str(results_directory / "app-headed-02-sequence.png"))
            page.wait_for_timeout(1_000)

            with page.expect_download() as download_info:
                download = page.evaluate(
                    """async (id) => {
                        const response = await fetch(
                            `/api/music/projects/${id}/export?subtype=PCM_16`,
                            {method: "POST"}
                        );
                        if (!response.ok) {
                            throw new Error(`WAV export failed: ${response.status}`);
                        }
                        const blob = await response.blob();
                        const url = URL.createObjectURL(blob);
                        const link = document.createElement("a");
                        link.href = url;
                        link.download = "app-headed-sequence.wav";
                        document.body.appendChild(link);
                        link.click();
                        link.remove();
                        setTimeout(() => URL.revokeObjectURL(url), 1000);
                        return {status: response.status, size: blob.size};
                    }""",
                    project_id,
                )
            saved_download = download_info.value
            assert download["status"] == 200
            assert download["size"] > 44
            saved_download.save_as(str(wav_output))
            assert wav_output.read_bytes().startswith(b"RIFF")
            page.screenshot(path=str(results_directory / "app-headed-03-export.png"))
            page.wait_for_timeout(1_000)
        finally:
            if project_id is not None:
                page.evaluate(
                    """async (id) => {
                        await fetch(`/api/music/projects/${id}`, {method: "DELETE"});
                    }""",
                    project_id,
                )
            browser.close()
