"""In-memory data models for the three-mode similarity experiment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from wavesearch.synth.models import SyntheticAudio


@dataclass(slots=True)
class AudioRepresentation:
    """A named, mono audio signal with its source metadata."""

    name: str
    samples: NDArray[np.float64]
    sample_rate: int
    duration: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string.")
        if (
            isinstance(self.sample_rate, bool)
            or not isinstance(self.sample_rate, (int, np.integer))
            or self.sample_rate <= 0
        ):
            raise ValueError("sample_rate must be a positive integer.")

        values = np.asarray(self.samples)
        if values.ndim not in (1, 2) or values.shape[0] == 0:
            raise ValueError("samples must be a non-empty mono or multichannel array.")
        if values.ndim == 2 and values.shape[1] == 0:
            raise ValueError("samples must contain at least one channel.")
        if values.dtype.kind not in "fiu":
            raise TypeError("samples must contain real numeric values.")
        if not np.isfinite(values).all():
            raise ValueError("samples must contain only finite values.")

        channel_count = 1 if values.ndim == 1 else values.shape[1]
        if values.ndim == 2:
            values = np.mean(values, axis=1, dtype=np.float64)
        values = np.ascontiguousarray(values, dtype=np.float64)
        actual_duration = values.size / int(self.sample_rate)

        if not np.isfinite(self.duration) or self.duration < 0:
            raise ValueError("duration must be finite and non-negative.")
        if self.duration and not np.isclose(
            self.duration, actual_duration, rtol=0, atol=1 / self.sample_rate
        ):
            raise ValueError("duration does not match the sample array.")

        self.samples = values
        self.sample_rate = int(self.sample_rate)
        self.duration = actual_duration
        self.metadata = dict(self.metadata)
        self.metadata.setdefault("channel_count", int(channel_count))


@dataclass(slots=True)
class WaveRepresentation:
    """Audio plus lazily calculated waveform, wavelet, and spectral data."""

    audio: AudioRepresentation
    normalized_waveform: NDArray[np.float64] = field(init=False)
    dwt_coefficients: tuple[NDArray[np.float64], ...] | None = None
    dwt_energy: NDArray[np.float64] | None = None
    cwt_coefficients: NDArray[np.complex128] | NDArray[np.float64] | None = None
    cwt_frequencies_hz: NDArray[np.float64] | None = None
    stft_magnitude: NDArray[np.float64] | None = None
    stft_frequencies_hz: NDArray[np.float64] | None = None
    stft_times_seconds: NDArray[np.float64] | None = None
    frequency_band_energy: NDArray[np.float64] | None = None
    features: dict[str, float] | None = None
    _cache: dict[tuple[object, ...], Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        samples = self.audio.samples
        peak = float(np.max(np.abs(samples)))
        self.normalized_waveform = (
            samples.copy() if peak == 0 else samples / peak
        ).astype(np.float64, copy=False)

    @property
    def name(self) -> str:
        """Return the source signal's name."""
        return self.audio.name

    @property
    def sample_rate(self) -> int:
        """Return the source signal's sample rate."""
        return self.audio.sample_rate

    @property
    def samples(self) -> NDArray[np.float64]:
        """Return the original mono samples."""
        return self.audio.samples


@dataclass(slots=True)
class SimilarityResult:
    """A normalized comparison score and its explainable components."""

    signal_a_name: str
    signal_b_name: str
    score: float
    component_scores: dict[str, float]
    mode: str
    explanation: str | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.score) or not 0 <= self.score <= 1:
            raise ValueError("score must be finite and between 0 and 1.")
        if any(
            not np.isfinite(value) or not 0 <= value <= 1
            for value in self.component_scores.values()
        ):
            raise ValueError("component scores must be between 0 and 1.")
        self.component_scores = dict(self.component_scores)


@dataclass(slots=True)
class InMemoryDataset:
    """A non-persistent collection of signals and cached representations."""

    signals: list[AudioRepresentation] = field(default_factory=list)
    representations: list[WaveRepresentation] = field(default_factory=list)

    def add_signal(
        self,
        audio: AudioInput,
        *,
        name: str | None = None,
        sample_rate: int | None = None,
    ) -> WaveRepresentation:
        """Add one signal and return its lazily analyzed representation."""
        from wavesearch.similarity.representations import create_representation

        representation = create_representation(
            audio, name=name, sample_rate=sample_rate
        )
        if any(item.name == representation.name for item in self.signals):
            raise ValueError(f"A signal named {representation.name!r} already exists.")
        self.signals.append(representation.audio)
        self.representations.append(representation)
        return representation

    def get_signal(self, name: str) -> AudioRepresentation:
        """Return a signal by name."""
        for signal_audio in self.signals:
            if signal_audio.name == name:
                return signal_audio
        raise KeyError(f"No signal named {name!r} is in the dataset.")

    def get_representation(self, name: str) -> WaveRepresentation:
        """Return a cached representation by signal name."""
        for representation in self.representations:
            if representation.name == name:
                return representation
        raise KeyError(f"No signal named {name!r} is in the dataset.")

    def __len__(self) -> int:
        return len(self.signals)


AudioInput: TypeAlias = (
    SyntheticAudio | AudioRepresentation | WaveRepresentation | NDArray[Any]
)
