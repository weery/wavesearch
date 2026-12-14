"""Audio clips arranged on a music project's beat timeline."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from wavesearch.synth.models import SyntheticAudio

if TYPE_CHECKING:
    from wavesearch.music.project import MusicProject


@dataclass(slots=True)
class Clip:
    """A generated or imported audio segment with beat-based placement."""

    audio: SyntheticAudio
    start_beats: float = 0.0
    volume: float = 1.0
    source_metadata: dict[str, Any] = field(default_factory=dict)
    clip_id: str = field(default_factory=lambda: str(uuid4()))

    def __post_init__(self) -> None:
        if not math.isfinite(self.start_beats) or self.start_beats < 0:
            raise ValueError("start_beats must be finite and non-negative.")
        if not math.isfinite(self.volume) or not 0 <= self.volume <= 1:
            raise ValueError("clip volume must be within [0, 1].")
        if not self.clip_id:
            raise ValueError("clip_id must not be empty.")
        self.source_metadata = dict(self.source_metadata)

    @property
    def duration_seconds(self) -> float:
        """Return the duration of the clip's source audio."""
        return self.audio.duration_seconds

    def duration_beats(self, project: MusicProject) -> float:
        """Return source duration in the project's beat units."""
        return self.duration_seconds / project.seconds_per_beat
