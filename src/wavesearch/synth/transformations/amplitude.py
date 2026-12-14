"""Amplitude and envelope transformations."""

import numpy as np

from wavesearch.synth.models import SyntheticAudio
from wavesearch.synth.transformations.base import transformed_audio


def gain(audio: SyntheticAudio, factor: float) -> SyntheticAudio:
    """Scale samples by a finite linear factor."""
    if not np.isfinite(factor):
        raise ValueError("factor must be finite.")
    return transformed_audio(
        audio,
        audio.samples * factor,
        name="gain",
        parameters={"factor": factor},
    )


def normalize(audio: SyntheticAudio, target_peak: float = 1.0) -> SyntheticAudio:
    """Scale a non-silent signal so its absolute peak equals target_peak."""
    if not np.isfinite(target_peak) or not 0 < target_peak <= 1:
        raise ValueError("target_peak must be finite and in (0, 1].")
    peak = audio.peak_amplitude
    if peak == 0:
        return transformed_audio(
            audio,
            audio.samples.copy(),
            name="normalize",
            parameters={"target_peak": target_peak, "applied_gain": 1.0},
        )
    factor = target_peak / peak
    return transformed_audio(
        audio,
        audio.samples * factor,
        name="normalize",
        parameters={"target_peak": target_peak, "applied_gain": factor},
    )


def adjust_dynamic_range(
    audio: SyntheticAudio,
    threshold_db: float = -20.0,
    ratio: float = 4.0,
) -> SyntheticAudio:
    """Apply a memoryless peak compressor above a dBFS threshold."""
    if not np.isfinite(threshold_db) or threshold_db > 0:
        raise ValueError("threshold_db must be finite and no greater than 0.")
    if not np.isfinite(ratio) or ratio < 1:
        raise ValueError("ratio must be finite and at least 1.")
    threshold = 10 ** (threshold_db / 20)
    magnitude = np.abs(audio.samples)
    above = magnitude > threshold
    compressed_magnitude = magnitude.copy()
    compressed_magnitude[above] = threshold * np.power(
        magnitude[above] / threshold, 1 / ratio
    )
    output = np.sign(audio.samples) * compressed_magnitude
    return transformed_audio(
        audio,
        output,
        name="adjust_dynamic_range",
        parameters={"threshold_db": threshold_db, "ratio": ratio},
    )


def _fade(
    audio: SyntheticAudio, duration_seconds: float, *, fade_in: bool
) -> SyntheticAudio:
    if not np.isfinite(duration_seconds) or duration_seconds < 0:
        raise ValueError("duration_seconds must be finite and non-negative.")
    frame_count = min(
        int(round(duration_seconds * audio.sample_rate)), audio.samples.shape[0]
    )
    envelope = np.ones(audio.samples.shape[0], dtype=np.float64)
    ramp = (
        np.linspace(0, 1, frame_count, endpoint=True) if frame_count else np.array([])
    )
    if frame_count:
        if fade_in:
            envelope[:frame_count] = ramp
            name = "fade_in"
        else:
            envelope[-frame_count:] = ramp[::-1]
            name = "fade_out"
    else:
        name = "fade_in" if fade_in else "fade_out"
    return transformed_audio(
        audio,
        audio.samples * envelope[:, np.newaxis],
        name=name,
        parameters={"duration_seconds": duration_seconds},
    )


def fade_in(audio: SyntheticAudio, duration_seconds: float) -> SyntheticAudio:
    """Apply a linear fade from silence to the original level."""
    return _fade(audio, duration_seconds, fade_in=True)


def fade_out(audio: SyntheticAudio, duration_seconds: float) -> SyntheticAudio:
    """Apply a linear fade from the original level to silence."""
    return _fade(audio, duration_seconds, fade_in=False)
