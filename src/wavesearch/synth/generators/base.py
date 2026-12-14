"""Common helpers for signal generators."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from wavesearch.synth.models import SyntheticAudio


def validate_sample_rate(sample_rate: int) -> None:
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
        raise TypeError("sample_rate must be an integer.")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")


def validate_duration(duration_seconds: float, sample_rate: int) -> int:
    validate_sample_rate(sample_rate)
    if not np.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("duration_seconds must be finite and positive.")
    frame_count = int(round(duration_seconds * sample_rate))
    if frame_count < 1:
        raise ValueError("duration_seconds is shorter than one sample.")
    return frame_count


def validate_frequency(frequency_hz: float, sample_rate: int) -> None:
    if not np.isfinite(frequency_hz) or frequency_hz <= 0:
        raise ValueError("frequency_hz must be finite and positive.")
    if frequency_hz >= sample_rate / 2:
        raise ValueError("frequency_hz must be below the Nyquist frequency.")


def validate_amplitude(amplitude: float, *, name: str = "amplitude") -> None:
    if not np.isfinite(amplitude) or not 0 <= amplitude <= 1:
        raise ValueError(f"{name} must be finite and between 0 and 1.")


def time_axis(frame_count: int, sample_rate: int) -> NDArray[np.float64]:
    return np.arange(frame_count, dtype=np.float64) / sample_rate


def make_audio(
    samples: np.ndarray,
    *,
    sample_rate: int,
    channels: int = 1,
    metadata: dict[str, Any],
) -> SyntheticAudio:
    if channels not in (1, 2):
        raise ValueError("channels must be 1 (mono) or 2 (stereo).")
    values = np.asarray(samples)
    if values.ndim == 1:
        values = values[:, np.newaxis]
    if values.shape[1] == 1 and channels == 2:
        values = np.repeat(values, 2, axis=1)
    elif values.shape[1] != channels:
        raise ValueError("The generated samples do not match channels.")
    return SyntheticAudio(
        samples=values,
        sample_rate=sample_rate,
        channels=channels,
        metadata=metadata,
    )
