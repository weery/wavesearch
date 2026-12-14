"""Periodic waveform generators."""

from typing import Any

import numpy as np
from scipy import signal

from wavesearch.synth.generators.base import (
    make_audio,
    time_axis,
    validate_amplitude,
    validate_duration,
    validate_frequency,
)
from wavesearch.synth.models import SyntheticAudio


def _generate_periodic(
    waveform: str,
    *,
    frequency_hz: float,
    duration_seconds: float,
    amplitude: float,
    phase: float,
    sample_rate: int,
    channels: int,
    duty_cycle: float = 0.5,
    seed: int | None = 0,
) -> SyntheticAudio:
    frame_count = validate_duration(duration_seconds, sample_rate)
    validate_frequency(frequency_hz, sample_rate)
    validate_amplitude(amplitude)
    if not np.isfinite(phase):
        raise ValueError("phase must be finite.")
    if not 0 < duty_cycle < 1:
        raise ValueError("duty_cycle must be between 0 and 1, exclusive.")

    phase_radians = (
        2 * np.pi * frequency_hz * time_axis(frame_count, sample_rate) + phase
    )
    if waveform == "sine":
        samples = np.sin(phase_radians)
    elif waveform == "square":
        samples = signal.square(phase_radians, duty=duty_cycle)
    elif waveform == "triangle":
        samples = signal.sawtooth(phase_radians, width=0.5)
    elif waveform == "sawtooth":
        samples = signal.sawtooth(phase_radians, width=1.0)
    else:
        raise ValueError(f"Unknown waveform: {waveform}")

    parameters: dict[str, Any] = {
        "frequency_hz": frequency_hz,
        "duration_seconds": duration_seconds,
        "amplitude": amplitude,
        "phase": phase,
        "sample_rate": sample_rate,
        "channels": channels,
        "seed": seed,
    }
    if waveform == "square":
        parameters["duty_cycle"] = duty_cycle
    return make_audio(
        amplitude * samples,
        sample_rate=sample_rate,
        channels=channels,
        metadata={"generator": waveform, "parameters": parameters},
    )


def generate_sine(
    frequency_hz: float,
    duration_seconds: float,
    amplitude: float = 0.8,
    phase: float = 0.0,
    sample_rate: int = 44_100,
    channels: int = 1,
    seed: int | None = 0,
) -> SyntheticAudio:
    """Generate a sine wave with phase in radians."""
    return _generate_periodic(
        "sine",
        frequency_hz=frequency_hz,
        duration_seconds=duration_seconds,
        amplitude=amplitude,
        phase=phase,
        sample_rate=sample_rate,
        channels=channels,
        seed=seed,
    )


def generate_square(
    frequency_hz: float,
    duration_seconds: float,
    amplitude: float = 0.8,
    duty_cycle: float = 0.5,
    phase: float = 0.0,
    sample_rate: int = 44_100,
    channels: int = 1,
    seed: int | None = 0,
) -> SyntheticAudio:
    """Generate a band-limited-sample square waveform."""
    return _generate_periodic(
        "square",
        frequency_hz=frequency_hz,
        duration_seconds=duration_seconds,
        amplitude=amplitude,
        phase=phase,
        sample_rate=sample_rate,
        channels=channels,
        duty_cycle=duty_cycle,
        seed=seed,
    )


def generate_triangle(
    frequency_hz: float,
    duration_seconds: float,
    amplitude: float = 0.8,
    phase: float = 0.0,
    sample_rate: int = 44_100,
    channels: int = 1,
    seed: int | None = 0,
) -> SyntheticAudio:
    """Generate a triangle wave."""
    return _generate_periodic(
        "triangle",
        frequency_hz=frequency_hz,
        duration_seconds=duration_seconds,
        amplitude=amplitude,
        phase=phase,
        sample_rate=sample_rate,
        channels=channels,
        seed=seed,
    )


def generate_sawtooth(
    frequency_hz: float,
    duration_seconds: float,
    amplitude: float = 0.8,
    phase: float = 0.0,
    sample_rate: int = 44_100,
    channels: int = 1,
    seed: int | None = 0,
) -> SyntheticAudio:
    """Generate a rising sawtooth wave."""
    return _generate_periodic(
        "sawtooth",
        frequency_hz=frequency_hz,
        duration_seconds=duration_seconds,
        amplitude=amplitude,
        phase=phase,
        sample_rate=sample_rate,
        channels=channels,
        seed=seed,
    )
