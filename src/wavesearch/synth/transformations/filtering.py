"""Digital filters for synthetic audio."""

import numpy as np
from scipy import signal

from wavesearch.synth.models import SyntheticAudio
from wavesearch.synth.transformations.base import transformed_audio


def _validate_cutoff(cutoff_hz: float, sample_rate: int) -> None:
    if not np.isfinite(cutoff_hz) or not 0 < cutoff_hz < sample_rate / 2:
        raise ValueError("Filter cutoff must be positive and below Nyquist.")


def _apply_sos(
    audio: SyntheticAudio,
    sos: np.ndarray,
    name: str,
    parameters: dict[str, float | int],
) -> SyntheticAudio:
    pad_length = min(3 * (2 * sos.shape[0] + 1), audio.samples.shape[0] - 1)
    if pad_length > 0:
        output = signal.sosfiltfilt(sos, audio.samples, axis=0, padlen=pad_length)
    else:
        output = signal.sosfilt(sos, audio.samples, axis=0)
    return transformed_audio(audio, output, name=name, parameters=parameters)


def low_pass_filter(
    audio: SyntheticAudio, cutoff_hz: float, order: int = 4
) -> SyntheticAudio:
    """Apply a zero-phase Butterworth low-pass filter."""
    _validate_cutoff(cutoff_hz, audio.sample_rate)
    if order < 1:
        raise ValueError("order must be positive.")
    sos = signal.butter(
        order, cutoff_hz, btype="lowpass", fs=audio.sample_rate, output="sos"
    )
    return _apply_sos(
        audio, sos, "low_pass_filter", {"cutoff_hz": cutoff_hz, "order": order}
    )


def high_pass_filter(
    audio: SyntheticAudio, cutoff_hz: float, order: int = 4
) -> SyntheticAudio:
    """Apply a zero-phase Butterworth high-pass filter."""
    _validate_cutoff(cutoff_hz, audio.sample_rate)
    if order < 1:
        raise ValueError("order must be positive.")
    sos = signal.butter(
        order, cutoff_hz, btype="highpass", fs=audio.sample_rate, output="sos"
    )
    return _apply_sos(
        audio, sos, "high_pass_filter", {"cutoff_hz": cutoff_hz, "order": order}
    )


def band_pass_filter(
    audio: SyntheticAudio, low_hz: float, high_hz: float, order: int = 4
) -> SyntheticAudio:
    """Apply a zero-phase Butterworth band-pass filter."""
    _validate_cutoff(low_hz, audio.sample_rate)
    _validate_cutoff(high_hz, audio.sample_rate)
    if low_hz >= high_hz:
        raise ValueError("low_hz must be below high_hz.")
    if order < 1:
        raise ValueError("order must be positive.")
    sos = signal.butter(
        order, (low_hz, high_hz), btype="bandpass", fs=audio.sample_rate, output="sos"
    )
    return _apply_sos(
        audio,
        sos,
        "band_pass_filter",
        {"low_hz": low_hz, "high_hz": high_hz, "order": order},
    )


def notch_filter(
    audio: SyntheticAudio, frequency_hz: float, quality_factor: float = 30.0
) -> SyntheticAudio:
    """Apply a zero-phase IIR notch filter."""
    _validate_cutoff(frequency_hz, audio.sample_rate)
    if not np.isfinite(quality_factor) or quality_factor <= 0:
        raise ValueError("quality_factor must be finite and positive.")
    numerator, denominator = signal.iirnotch(
        frequency_hz, quality_factor, fs=audio.sample_rate
    )
    pad_length = min(
        3 * max(len(numerator), len(denominator)), audio.samples.shape[0] - 1
    )
    output = (
        signal.filtfilt(
            numerator, denominator, audio.samples, axis=0, padlen=pad_length
        )
        if pad_length > 0
        else signal.lfilter(numerator, denominator, audio.samples, axis=0)
    )
    return transformed_audio(
        audio,
        output,
        name="notch_filter",
        parameters={"frequency_hz": frequency_hz, "quality_factor": quality_factor},
    )
