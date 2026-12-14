"""JSON project persistence with separately stored WAV clip assets."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import UUID

from wavesearch.music.clip import Clip
from wavesearch.music.project import MusicProject
from wavesearch.music.track import Track
from wavesearch.synth import read_wav, save_wav

_PROJECT_SCHEMA_VERSION = 1
_PROJECT_ID_PATTERN = re.compile(r"^[0-9a-fA-F-]{36}$")


class ProjectStore:
    """Save and reopen projects under a user-selected directory."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def save(self, project: MusicProject) -> Path:
        """Persist project structure as JSON and audio as separate float WAVs."""
        self._validate_project_id(project.project_id)
        project_directory = self.root / project.project_id
        assets_directory = project_directory / "assets"
        assets_directory.mkdir(parents=True, exist_ok=True)

        tracks: list[dict[str, Any]] = []
        for track_index, track in enumerate(project.tracks):
            clips: list[dict[str, Any]] = []
            for clip_index, clip in enumerate(track.clips):
                asset_name = f"track-{track_index:04d}-clip-{clip_index:04d}.wav"
                save_wav(clip.audio, assets_directory / asset_name, subtype="FLOAT")
                clips.append(
                    {
                        "clip_id": clip.clip_id,
                        "asset": f"assets/{asset_name}",
                        "start_beats": clip.start_beats,
                        "volume": clip.volume,
                        "source_metadata": clip.source_metadata,
                    }
                )
            tracks.append(
                {
                    "track_id": track.track_id,
                    "name": track.name,
                    "instrument": track.instrument,
                    "volume": track.volume,
                    "muted": track.muted,
                    "clips": clips,
                }
            )

        data = {
            "schema_version": _PROJECT_SCHEMA_VERSION,
            "project_id": project.project_id,
            "name": project.name,
            "tempo": project.tempo,
            "time_signature": list(project.time_signature),
            "sample_rate": project.sample_rate,
            "tracks": tracks,
        }
        project_path = project_directory / "project.json"
        temporary_path = project_path.with_suffix(".json.tmp")
        try:
            with temporary_path.open("w", encoding="utf-8") as file:
                json.dump(data, file, indent=2, sort_keys=True)
                file.write("\n")
            temporary_path.replace(project_path)
        except (OSError, TypeError, ValueError):
            temporary_path.unlink(missing_ok=True)
            raise
        return project_path

    def load(self, project_id: str) -> MusicProject:
        """Load a project and its WAV assets, rejecting unsupported schemas."""
        self._validate_project_id(project_id)
        project_path = self.root / project_id / "project.json"
        with project_path.open(encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict):
            raise ValueError("Project file must contain a JSON object.")
        if data.get("schema_version") != _PROJECT_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported music project schema version: "
                f"{data.get('schema_version')!r}."
            )
        if data.get("project_id") != project_id:
            raise ValueError("Project ID does not match the project directory.")

        project = MusicProject(
            name=data["name"],
            tempo=data["tempo"],
            time_signature=tuple(data["time_signature"]),
            sample_rate=data["sample_rate"],
            project_id=data["project_id"],
        )
        for track_data in data["tracks"]:
            track = Track(
                name=track_data["name"],
                instrument=track_data["instrument"],
                volume=track_data["volume"],
                muted=track_data["muted"],
                track_id=track_data["track_id"],
            )
            for clip_data in track_data["clips"]:
                asset_path = self._asset_path(project_path.parent, clip_data["asset"])
                clip = Clip(
                    audio=read_wav(asset_path),
                    start_beats=clip_data["start_beats"],
                    volume=clip_data["volume"],
                    source_metadata=clip_data["source_metadata"],
                    clip_id=clip_data["clip_id"],
                )
                track.add_clip(clip)
            project.tracks.append(track)
        project._validate_unique_track_names()
        return project

    def list_projects(self) -> list[dict[str, str]]:
        """Return persisted project IDs and names, skipping unrelated folders."""
        if not self.root.exists():
            return []
        projects = []
        for project_path in sorted(self.root.glob("*/project.json")):
            with project_path.open(encoding="utf-8") as file:
                data = json.load(file)
            if (
                isinstance(data, dict)
                and data.get("schema_version") == _PROJECT_SCHEMA_VERSION
            ):
                projects.append(
                    {
                        "project_id": str(data["project_id"]),
                        "name": str(data["name"]),
                    }
                )
        return projects

    def delete(self, project_id: str) -> None:
        """Delete a project directory and its assets."""
        self._validate_project_id(project_id)
        project_directory = self.root / project_id
        if not (project_directory / "project.json").is_file():
            raise FileNotFoundError(f"No persisted project with ID {project_id!r}.")
        shutil.rmtree(project_directory)

    @staticmethod
    def _validate_project_id(project_id: str) -> None:
        if not _PROJECT_ID_PATTERN.fullmatch(project_id):
            raise ValueError("project_id must be a UUID.")
        UUID(project_id)

    @staticmethod
    def _asset_path(project_directory: Path, asset_reference: str) -> Path:
        asset = PurePosixPath(asset_reference)
        if (
            asset.is_absolute()
            or len(asset.parts) != 2
            or asset.parts[0] != "assets"
            or asset.parts[1] in {".", ".."}
            or "\\" in asset_reference
            or ":" in asset.parts[1]
            or not asset.parts[1].lower().endswith(".wav")
        ):
            raise ValueError("Invalid project asset reference.")
        return project_directory / "assets" / asset.parts[1]
