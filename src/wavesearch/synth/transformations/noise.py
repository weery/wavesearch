"""Noise mixing transformations, including SNR-controlled addition."""

import numpy as np

from wavesearch.synth.generators.noise import NoiseKind, generate_noise
from wavesearch.synth.models import SyntheticAudio
from wavesearch.synth.transformations.base import transformed_audio


def add_noise(
    audio: SyntheticAudio,
    kind: NoiseKind = "white",
    amplitude: float = 0.05,
    seed: int | None = 0,
) -> SyntheticAudio:
    """Mix seeded noise into a signal and apply a global peak limiter if needed."""
    noise = generate_noise(
        kind,
        audio.duration_seconds,
        amplitude=amplitude,
        sample_rate=audio.sample_rate,
        channels=audio.channels or 1,
        seed=seed,
    )
    mixed = audio.samples.astype(np.float64) + noise.samples
    peak = float(np.max(np.abs(mixed)))
    limiter_gain = 1.0 if peak <= 1 else 1 / peak
    mixed *= limiter_gain
    return transformed_audio(
        audio,
        mixed,
        name=f"add_{kind}_noise",
        parameters={"amplitude": amplitude, "seed": seed},
        metadata={"limiter_gain": limiter_gain},
    )


def add_white_noise(
    audio: SyntheticAudio, amplitude: float = 0.05, seed: int | None = 0
) -> SyntheticAudio:
    """Mix reproducible white noise into an audio signal."""
    return add_noise(audio, "white", amplitude, seed)


def add_pink_noise(
    audio: SyntheticAudio, amplitude: float = 0.05, seed: int | None = 0
) -> SyntheticAudio:
    """Mix reproducible pink noise into an audio signal."""
    return add_noise(audio, "pink", amplitude, seed)


def add_brown_noise(
    audio: SyntheticAudio, amplitude: float = 0.05, seed: int | None = 0
) -> SyntheticAudio:
    """Mix reproducible brown noise into an audio signal."""
    return add_noise(audio, "brown", amplitude, seed)


def add_noise_at_snr(
    audio: SyntheticAudio,
    snr_db: float,
    kind: NoiseKind = "white",
    seed: int | None = 0,
) -> SyntheticAudio:
    """Add noise at a target RMS signal-to-noise ratio in decibels."""
    if not np.isfinite(snr_db):
        raise ValueError("snr_db must be finite.")
    signal_rms = audio.rms
    if signal_rms == 0:
        raise ValueError("Cannot set SNR for a silent input signal.")
    noise_rms = signal_rms / (10 ** (snr_db / 20))
    raw_noise = generate_noise(
        kind,
        audio.duration_seconds,
        rms=min(noise_rms, 1.0),
        sample_rate=audio.sample_rate,
        channels=audio.channels or 1,
        seed=seed,
    )
    actual_noise_rms = raw_noise.rms
    if actual_noise_rms == 0:
        raise ValueError("Generated noise has zero RMS.")
    scaled_noise = raw_noise.samples * (noise_rms / actual_noise_rms)
    mixed = audio.samples.astype(np.float64) + scaled_noise
    peak = float(np.max(np.abs(mixed)))
    limiter_gain = 1.0 if peak <= 1 else 1 / peak
    mixed *= limiter_gain
    achieved_snr = 20 * np.log10(signal_rms / noise_rms)
    return transformed_audio(
        audio,
        mixed,
        name="add_noise_at_snr",
        parameters={"snr_db": snr_db, "kind": kind, "seed": seed},
        metadata={
            "requested_snr_db": snr_db,
            "achieved_snr_db_before_limiter": float(achieved_snr),
            "limiter_gain": limiter_gain,
        },
    )
