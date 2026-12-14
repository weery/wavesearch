"""Shared data models for generated audio."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(slots=True)
class SyntheticAudio:
    """Audio samples and the metadata needed to describe their origin.

    Samples are stored as a two-dimensional ``(frames, channels)`` float array.
    One-dimensional input is converted to a mono array.
    """

    samples: NDArray[np.floating]
    sample_rate: int
    channels: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    signal_id: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.sample_rate, bool) or not isinstance(self.sample_rate, int):
            raise TypeError("sample_rate must be an integer.")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")

        samples = np.asarray(self.samples)
        if samples.ndim == 1:
            samples = samples[:, np.newaxis]
        if samples.ndim != 2 or samples.shape[0] == 0 or samples.shape[1] == 0:
            raise ValueError(
                "samples must have shape (frames, channels) and be non-empty."
            )
        if samples.dtype.kind not in "fiu":
            raise TypeError("samples must contain real numeric values.")
        if not np.isfinite(samples).all():
            raise ValueError("samples must contain only finite values.")

        if samples.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            samples = samples.astype(np.float32)
        if not samples.flags.c_contiguous:
            samples = np.ascontiguousarray(samples)

        actual_channels = int(samples.shape[1])
        if self.channels is not None and self.channels != actual_channels:
            raise ValueError("channels does not match the sample array.")
        self.channels = actual_channels
        self.samples = samples
        self.metadata = dict(self.metadata)
        if not self.signal_id:
            digest = hashlib.sha256()
            digest.update(str(self.sample_rate).encode("ascii"))
            digest.update(str(samples.shape).encode("ascii"))
            digest.update(samples.tobytes())
            self.signal_id = digest.hexdigest()[:20]

    @property
    def duration_seconds(self) -> float:
        """Return the sample duration in seconds."""
        return self.samples.shape[0] / self.sample_rate

    @property
    def peak_amplitude(self) -> float:
        """Return the largest absolute sample value."""
        return float(np.max(np.abs(self.samples)))

    @property
    def rms(self) -> float:
        """Return the root-mean-square amplitude across all channels."""
        return float(np.sqrt(np.mean(np.square(self.samples, dtype=np.float64))))
