"""Deterministic frequency sweep generators."""

import numpy as np

from wavesearch.synth.generators.base import (
    make_audio,
    time_axis,
    validate_amplitude,
    validate_duration,
)
from wavesearch.synth.models import SyntheticAudio


def _generate_sweep(
    sweep_type: str,
    start_frequency_hz: float,
    end_frequency_hz: float,
    duration_seconds: float,
    amplitude: float,
    sample_rate: int,
    channels: int,
    seed: int | None,
) -> SyntheticAudio:
    frame_count = validate_duration(duration_seconds, sample_rate)
    nyquist = sample_rate / 2
    if (
        not np.isfinite(start_frequency_hz)
        or not np.isfinite(end_frequency_hz)
        or start_frequency_hz <= 0
        or end_frequency_hz <= 0
        or start_frequency_hz >= nyquist
        or end_frequency_hz >= nyquist
    ):
        raise ValueError("Sweep frequencies must be positive and below Nyquist.")
    validate_amplitude(amplitude)
    progress = np.arange(frame_count, dtype=np.float64) / max(frame_count - 1, 1)

    if sweep_type == "linear":
        frequencies = (
            start_frequency_hz + (end_frequency_hz - start_frequency_hz) * progress
        )
        phase = (
            2
            * np.pi
            * (
                start_frequency_hz * time_axis(frame_count, sample_rate)
                + (end_frequency_hz - start_frequency_hz)
                * time_axis(frame_count, sample_rate) ** 2
                / (2 * duration_seconds)
            )
        )
    else:
        ratio = end_frequency_hz / start_frequency_hz
        frequencies = start_frequency_hz * np.power(ratio, progress)
        phase = (
            2
            * np.pi
            * np.concatenate(([0.0], np.cumsum(frequencies[:-1]) / sample_rate))
        )

    if np.max(frequencies) >= nyquist:
        raise ValueError("Sweep reaches or exceeds the Nyquist frequency.")
    return make_audio(
        amplitude * np.sin(phase),
        sample_rate=sample_rate,
        channels=channels,
        metadata={
            "generator": f"{sweep_type}_sweep",
            "parameters": {
                "start_frequency_hz": start_frequency_hz,
                "end_frequency_hz": end_frequency_hz,
                "duration_seconds": duration_seconds,
                "amplitude": amplitude,
                "sample_rate": sample_rate,
                "channels": channels,
                "seed": seed,
            },
            "frequency_trajectory_hz": [
                float(frequencies[0]),
                float(frequencies[-1]),
            ],
        },
    )


def generate_linear_sweep(
    start_frequency_hz: float,
    end_frequency_hz: float,
    duration_seconds: float,
    amplitude: float = 0.8,
    sample_rate: int = 44_100,
    channels: int = 1,
    seed: int | None = 0,
) -> SyntheticAudio:
    """Generate a chirp with a linearly changing instantaneous frequency."""
    return _generate_sweep(
        "linear",
        start_frequency_hz,
        end_frequency_hz,
        duration_seconds,
        amplitude,
        sample_rate,
        channels,
        seed,
    )


def generate_logarithmic_sweep(
    start_frequency_hz: float,
    end_frequency_hz: float,
    duration_seconds: float,
    amplitude: float = 0.8,
    sample_rate: int = 44_100,
    channels: int = 1,
    seed: int | None = 0,
) -> SyntheticAudio:
    """Generate a geometric-frequency sweep (constant ratio per unit time)."""
    return _generate_sweep(
        "logarithmic",
        start_frequency_hz,
        end_frequency_hz,
        duration_seconds,
        amplitude,
        sample_rate,
        channels,
        seed,
    )


def generate_exponential_sweep(
    start_frequency_hz: float,
    end_frequency_hz: float,
    duration_seconds: float,
    amplitude: float = 0.8,
    sample_rate: int = 44_100,
    channels: int = 1,
    seed: int | None = 0,
) -> SyntheticAudio:
    """Generate an exponential chirp; mathematically this is logarithmic sweep."""
    return _generate_sweep(
        "exponential",
        start_frequency_hz,
        end_frequency_hz,
        duration_seconds,
        amplitude,
        sample_rate,
        channels,
        seed,
    )
