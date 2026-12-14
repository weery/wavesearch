"""Tracks group clips that share an instrument and playback controls."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from uuid import uuid4

from wavesearch.music.clip import Clip


@dataclass(slots=True)
class Track:
    """A named instrument lane with volume, mute, and clips."""

    name: str
    instrument: str = "piano"
    volume: float = 1.0
    muted: bool = False
    clips: list[Clip] = field(default_factory=list)
    track_id: str = field(default_factory=lambda: str(uuid4()))

    def __post_init__(self) -> None:
        self.name = self.name.strip()
        self.instrument = self.instrument.strip().lower()
        if not self.name:
            raise ValueError("Track name must not be empty.")
        if not self.instrument:
            raise ValueError("Track instrument must not be empty.")
        if not math.isfinite(self.volume) or not 0 <= self.volume <= 1:
            raise ValueError("Track volume must be within [0, 1].")
        if not self.track_id:
            raise ValueError("track_id must not be empty.")

    def add_clip(self, clip: Clip) -> Clip:
        """Append a clip to this track."""
        if any(existing.clip_id == clip.clip_id for existing in self.clips):
            raise ValueError(f"Clip ID already exists on track {self.name!r}.")
        self.clips.append(clip)
        return clip

    def get_clip(self, clip_id: str) -> Clip:
        """Find a clip on this track by ID."""
        for clip in self.clips:
            if clip.clip_id == clip_id:
                return clip
        raise KeyError(f"No clip with ID {clip_id!r} on track {self.name!r}.")

    def remove_clip(self, clip_id: str) -> Clip:
        """Remove and return a clip by ID."""
        for index, clip in enumerate(self.clips):
            if clip.clip_id == clip_id:
                return self.clips.pop(index)
        raise KeyError(f"No clip with ID {clip_id!r} on track {self.name!r}.")
