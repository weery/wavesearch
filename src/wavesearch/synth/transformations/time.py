"""Time-domain transformations with explicit pitch semantics."""

import numpy as np
from scipy import signal

from wavesearch.synth.models import SyntheticAudio
from wavesearch.synth.transformations.base import transformed_audio


def time_stretch(audio: SyntheticAudio, factor: float) -> SyntheticAudio:
    """Change duration with a phase vocoder while approximately preserving pitch.

    ``factor > 1`` lengthens the signal. Very short clips are rejected because
    they do not contain enough frames for a meaningful phase-vocoder analysis.
    """
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("factor must be finite and positive.")
    if np.isclose(factor, 1.0):
        output = audio.samples.copy()
    else:
        output = np.column_stack(
            [_phase_vocoder(channel, factor) for channel in audio.samples.T]
        )
    return transformed_audio(
        audio,
        output,
        name="time_stretch",
        parameters={"duration_factor": factor, "pitch_preserving": True},
    )


def _phase_vocoder(samples: np.ndarray, factor: float) -> np.ndarray:
    target_length = int(round(samples.size * factor))
    if samples.size < 32:
        raise ValueError("Time stretching requires at least 32 samples.")
    n_fft = min(2048, 2 ** int(np.floor(np.log2(samples.size))))
    n_fft = max(32, n_fft)
    hop = max(1, n_fft // 4)
    _, _, spectrum = signal.stft(
        samples,
        nperseg=n_fft,
        noverlap=n_fft - hop,
        boundary="zeros",
        padded=True,
    )
    time_steps = np.arange(0, spectrum.shape[1], 1 / factor, dtype=np.float64)
    output_spectrum = np.empty(
        (spectrum.shape[0], time_steps.size), dtype=np.complex128
    )
    phase_advance = 2 * np.pi * hop * np.arange(spectrum.shape[0]) / n_fft
    phase_accumulator = np.angle(spectrum[:, 0])

    for output_index, step in enumerate(time_steps):
        left = min(int(step), spectrum.shape[1] - 1)
        right = min(left + 1, spectrum.shape[1] - 1)
        fraction = step - left
        magnitude = (1 - fraction) * np.abs(spectrum[:, left]) + fraction * np.abs(
            spectrum[:, right]
        )
        output_spectrum[:, output_index] = magnitude * np.exp(1j * phase_accumulator)
        phase_delta = np.angle(spectrum[:, right]) - np.angle(spectrum[:, left])
        phase_delta -= phase_advance
        phase_delta -= 2 * np.pi * np.round(phase_delta / (2 * np.pi))
        phase_accumulator += phase_advance + phase_delta

    _, stretched = signal.istft(
        output_spectrum,
        nperseg=n_fft,
        noverlap=n_fft - hop,
        input_onesided=True,
        boundary=True,
    )
    if stretched.size < target_length:
        stretched = np.pad(stretched, (0, target_length - stretched.size))
    return stretched[:target_length]


def change_playback_rate(audio: SyntheticAudio, rate: float) -> SyntheticAudio:
    """Change speed and pitch together; rates above one play faster and higher."""
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("rate must be finite and positive.")
    target_length = max(1, int(round(audio.samples.shape[0] / rate)))
    output = signal.resample(audio.samples, target_length, axis=0)
    return transformed_audio(
        audio,
        output,
        name="change_playback_rate",
        parameters={"rate": rate, "pitch_preserving": False},
    )


def crop(
    audio: SyntheticAudio, start_seconds: float, end_seconds: float
) -> SyntheticAudio:
    """Extract the half-open interval ``[start_seconds, end_seconds)``."""
    if (
        not np.isfinite(start_seconds)
        or not np.isfinite(end_seconds)
        or start_seconds < 0
        or end_seconds <= start_seconds
        or end_seconds > audio.duration_seconds
    ):
        raise ValueError("Crop interval must be valid and within the signal.")
    start = int(round(start_seconds * audio.sample_rate))
    end = int(round(end_seconds * audio.sample_rate))
    if end <= start:
        raise ValueError("Crop interval is shorter than one sample.")
    return transformed_audio(
        audio,
        audio.samples[start:end],
        name="crop",
        parameters={"start_seconds": start_seconds, "end_seconds": end_seconds},
    )


def pad(
    audio: SyntheticAudio,
    before_seconds: float = 0.0,
    after_seconds: float = 0.0,
) -> SyntheticAudio:
    """Pad audio with silence before and/or after its samples."""
    if (
        not np.isfinite(before_seconds)
        or not np.isfinite(after_seconds)
        or before_seconds < 0
        or after_seconds < 0
    ):
        raise ValueError("Padding durations must be finite and non-negative.")
    before = int(round(before_seconds * audio.sample_rate))
    after = int(round(after_seconds * audio.sample_rate))
    output = np.pad(audio.samples, ((before, after), (0, 0)))
    return transformed_audio(
        audio,
        output,
        name="pad",
        parameters={
            "before_seconds": before_seconds,
            "after_seconds": after_seconds,
        },
    )
