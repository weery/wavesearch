"""Project model and beat/time conversion."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from uuid import uuid4

from wavesearch.music.track import Track


@dataclass(slots=True)
class MusicProject:
    """A tempo-based arrangement of audio tracks."""

    name: str
    tempo: float = 120.0
    time_signature: tuple[int, int] = (4, 4)
    sample_rate: int = 44_100
    tracks: list[Track] = field(default_factory=list)
    project_id: str = field(default_factory=lambda: str(uuid4()))

    def __post_init__(self) -> None:
        self.name = self.name.strip()
        if not self.name:
            raise ValueError("Project name must not be empty.")
        self.set_tempo(self.tempo)
        self.set_time_signature(self.time_signature)
        if (
            isinstance(self.sample_rate, bool)
            or not isinstance(self.sample_rate, int)
            or self.sample_rate <= 0
        ):
            raise ValueError("sample_rate must be a positive integer.")
        if not self.project_id:
            raise ValueError("project_id must not be empty.")
        self._validate_unique_track_names()

    @property
    def seconds_per_beat(self) -> float:
        """Duration of the time-signature beat unit in seconds."""
        return 60.0 / self.tempo * (4.0 / self.time_signature[1])

    @property
    def total_duration_seconds(self) -> float:
        """Return the latest clip end time, or zero for an empty project."""
        end_times = (
            clip.start_beats * self.seconds_per_beat + clip.duration_seconds
            for track in self.tracks
            for clip in track.clips
        )
        return max(end_times, default=0.0)

    def set_tempo(self, tempo: float) -> None:
        """Set a finite, positive tempo in beats per minute."""
        if isinstance(tempo, bool) or not math.isfinite(tempo) or tempo <= 0:
            raise ValueError("tempo must be finite and positive.")
        self.tempo = float(tempo)

    def set_time_signature(self, time_signature: tuple[int, int]) -> None:
        """Set a positive meter with a power-of-two denominator."""
        if (
            len(time_signature) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
                for value in time_signature
            )
            or time_signature[1] & (time_signature[1] - 1)
        ):
            raise ValueError(
                "time_signature must have a positive numerator and "
                "power-of-two denominator."
            )
        self.time_signature = time_signature

    def add_track(
        self,
        name: str,
        instrument: str = "piano",
        volume: float = 1.0,
    ) -> Track:
        """Create and append a track, requiring a unique case-insensitive name."""
        if any(
            track.name.casefold() == name.strip().casefold() for track in self.tracks
        ):
            raise ValueError(f"A track named {name!r} already exists.")
        track = Track(name=name, instrument=instrument, volume=volume)
        self.tracks.append(track)
        return track

    def get_track(self, track_id_or_name: str) -> Track:
        """Resolve a track by ID or case-insensitive name."""
        for track in self.tracks:
            if (
                track.track_id == track_id_or_name
                or track.name.casefold() == track_id_or_name.casefold()
            ):
                return track
        raise KeyError(f"No track with ID or name {track_id_or_name!r}.")

    def remove_track(self, track_id_or_name: str) -> Track:
        """Remove and return a track."""
        track = self.get_track(track_id_or_name)
        self.tracks = [item for item in self.tracks if item.track_id != track.track_id]
        return track

    def _validate_unique_track_names(self) -> None:
        names = [track.name.casefold() for track in self.tracks]
        if len(names) != len(set(names)):
            raise ValueError("Track names must be unique within a project.")
