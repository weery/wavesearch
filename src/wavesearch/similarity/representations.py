"""Lazy numerical representations for in-memory audio signals."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import pywt
from numpy.typing import NDArray
from scipy import signal

from wavesearch.similarity.models import (
    AudioInput,
    AudioRepresentation,
    WaveRepresentation,
)
from wavesearch.synth.models import SyntheticAudio

DEFAULT_FREQUENCY_BANDS: tuple[tuple[float, float], ...] = (
    (0, 125),
    (125, 250),
    (250, 500),
    (500, 1_000),
    (1_000, 2_000),
    (2_000, 4_000),
    (4_000, 8_000),
    (8_000, 16_000),
    (16_000, float("inf")),
)


def to_audio_representation(
    audio: AudioInput,
    *,
    name: str | None = None,
    sample_rate: int | None = None,
) -> AudioRepresentation:
    """Adapt synth audio, an existing representation, or an array to mono."""
    if isinstance(audio, WaveRepresentation):
        if sample_rate is not None:
            raise ValueError("sample_rate is already defined by the representation.")
        return audio.audio
    if isinstance(audio, AudioRepresentation):
        if sample_rate is not None:
            raise ValueError("sample_rate is already defined by the representation.")
        if name is None or name == audio.name:
            return audio
        return AudioRepresentation(
            name, audio.samples, audio.sample_rate, metadata=audio.metadata
        )
    if isinstance(audio, SyntheticAudio):
        selected_name = name or str(
            audio.metadata.get("generator") or audio.signal_id or "audio"
        )
        return AudioRepresentation(
            selected_name,
            np.asarray(audio.samples, dtype=np.float64),
            audio.sample_rate,
            metadata={
                **audio.metadata,
                "signal_id": audio.signal_id,
                "channel_count": audio.channels or 1,
            },
        )
    if sample_rate is None:
        raise ValueError("sample_rate is required when adapting a NumPy array.")
    return AudioRepresentation(name or "audio", audio, sample_rate)


def create_representation(
    audio: AudioInput,
    *,
    name: str | None = None,
    sample_rate: int | None = None,
) -> WaveRepresentation:
    """Create a lazy representation; transforms run only when requested."""
    if isinstance(audio, WaveRepresentation):
        if name is not None and name != audio.name:
            raise ValueError("Cannot rename an existing WaveRepresentation.")
        if sample_rate is not None:
            raise ValueError("sample_rate is already defined by the representation.")
        return audio
    return WaveRepresentation(
        to_audio_representation(audio, name=name, sample_rate=sample_rate)
    )


def compute_dwt(
    representation: WaveRepresentation,
    *,
    wavelet: str = "db4",
    level: int = 5,
) -> tuple[NDArray[np.float64], ...]:
    """Calculate and cache a multilevel DWT and normalized energy by level."""
    if isinstance(level, bool) or not isinstance(level, int) or level < 1:
        raise ValueError("level must be a positive integer.")
    if not wavelet:
        raise ValueError("wavelet must be a non-empty name.")

    wavelet_object = getattr(pywt, "Wavelet")(wavelet)
    max_level = pywt.dwt_max_level(representation.samples.size, wavelet_object.dec_len)
    actual_level = min(level, max_level)
    key = ("dwt", wavelet, actual_level)
    cached = representation._cache.get(key)
    if cached is not None:
        return cast(tuple[NDArray[np.float64], ...], cached)

    coefficients = tuple(
        np.asarray(values, dtype=np.float64)
        for values in pywt.wavedec(
            representation.normalized_waveform,
            wavelet_object,
            mode="symmetric",
            level=actual_level,
        )
    )
    energies = np.asarray(
        [np.sum(np.square(values, dtype=np.float64)) for values in coefficients],
        dtype=np.float64,
    )
    total_energy = float(np.sum(energies))
    if total_energy:
        energies /= total_energy
    representation._cache[key] = coefficients
    representation._cache[("dwt-energy", wavelet, actual_level)] = energies
    representation.dwt_coefficients = coefficients
    representation.dwt_energy = energies
    return coefficients


def compute_dwt_energy(
    representation: WaveRepresentation,
    *,
    wavelet: str = "db4",
    level: int = 5,
) -> NDArray[np.float64]:
    """Return normalized DWT energy for the approximation and detail levels."""
    compute_dwt(representation, wavelet=wavelet, level=level)
    actual_level = min(
        level,
        pywt.dwt_max_level(
            representation.samples.size, _wavelet_filter_length(wavelet)
        ),
    )
    cached = representation._cache[("dwt-energy", wavelet, actual_level)]
    return cast(NDArray[np.float64], cached)


def compute_cwt(
    representation: WaveRepresentation,
    *,
    scales: Sequence[float] | NDArray[np.generic] | None = None,
    wavelet: str = "morl",
) -> tuple[NDArray[Any], NDArray[np.float64]]:
    """Calculate CWT coefficients and their scale-derived frequencies."""
    scale_values = np.asarray(
        np.arange(1, 33) if scales is None else scales, dtype=np.float64
    )
    if (
        scale_values.ndim != 1
        or scale_values.size == 0
        or not np.isfinite(scale_values).all()
        or np.any(scale_values <= 0)
    ):
        raise ValueError("scales must be a non-empty sequence of positive values.")
    key = ("cwt", wavelet, *scale_values.tolist())
    cached = representation._cache.get(key)
    if cached is not None:
        coefficients, frequencies = cast(
            tuple[NDArray[Any], NDArray[np.float64]], cached
        )
        return coefficients, frequencies

    coefficients, frequencies = pywt.cwt(
        representation.normalized_waveform,
        scale_values,
        wavelet,
        sampling_period=1 / representation.sample_rate,
        method="fft",
    )
    coefficients = np.asarray(coefficients)
    frequencies = np.asarray(frequencies, dtype=np.float64)
    result = (coefficients, frequencies)
    representation._cache[key] = result
    representation.cwt_coefficients = coefficients
    representation.cwt_frequencies_hz = frequencies
    return result


def compute_stft(
    representation: WaveRepresentation,
    *,
    nperseg: int = 2_048,
    hop_length: int = 512,
    window: str = "hann",
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Calculate the STFT magnitude, frequency bins, and time bins."""
    if isinstance(nperseg, bool) or not isinstance(nperseg, int) or nperseg < 1:
        raise ValueError("nperseg must be a positive integer.")
    if (
        isinstance(hop_length, bool)
        or not isinstance(hop_length, int)
        or hop_length < 1
    ):
        raise ValueError("hop_length must be a positive integer.")
    if window not in {"hann", "hamming", "blackman", "boxcar"}:
        raise ValueError("window must be hann, hamming, blackman, or boxcar.")

    segment_length = min(nperseg, representation.samples.size)
    actual_hop = min(hop_length, segment_length)
    key = ("stft", segment_length, actual_hop, window)
    cached = representation._cache.get(key)
    if cached is not None:
        return cast(
            tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
            cached,
        )

    frequencies, times, coefficients = signal.stft(
        representation.normalized_waveform,
        fs=representation.sample_rate,
        window=window,
        nperseg=segment_length,
        noverlap=segment_length - actual_hop,
        boundary=None,
        padded=False,
    )
    result = (
        np.asarray(frequencies, dtype=np.float64),
        np.asarray(times, dtype=np.float64),
        np.asarray(np.abs(coefficients), dtype=np.float64),
    )
    representation._cache[key] = result
    representation.stft_frequencies_hz = result[0]
    representation.stft_times_seconds = result[1]
    representation.stft_magnitude = result[2]
    return result


def compute_frequency_band_energy(
    representation: WaveRepresentation,
    *,
    bands: Sequence[tuple[float, float]] = DEFAULT_FREQUENCY_BANDS,
) -> NDArray[np.float64]:
    """Return normalized mean spectral energy in fixed or custom Hz bands."""
    normalized_bands = tuple((float(low), float(high)) for low, high in bands)
    if not normalized_bands or any(
        not np.isfinite(low) or low < 0 or high <= low for low, high in normalized_bands
    ):
        raise ValueError("bands must contain increasing, non-negative Hz ranges.")
    key = ("frequency-bands", *normalized_bands)
    cached = representation._cache.get(key)
    if cached is not None:
        return cast(NDArray[np.float64], cached)

    frequencies, _, magnitude = compute_stft(representation)
    power = np.mean(np.square(magnitude, dtype=np.float64), axis=1)
    values = np.asarray(
        [
            np.sum(power[(frequencies >= low) & (frequencies < high)])
            for low, high in normalized_bands
        ],
        dtype=np.float64,
    )
    total = float(np.sum(values))
    if total:
        values /= total
    representation._cache[key] = values
    representation.frequency_band_energy = values
    return values


def compute_features(representation: WaveRepresentation) -> dict[str, float]:
    """Calculate basic time-domain and spectral summary features."""
    key = ("features",)
    cached = representation._cache.get(key)
    if cached is not None:
        return cast(dict[str, float], cached)

    frequencies, _, magnitude = compute_stft(representation)
    power = np.mean(np.square(magnitude, dtype=np.float64), axis=1)
    total_power = float(np.sum(power))
    if total_power:
        centroid = float(np.sum(frequencies * power) / total_power)
        bandwidth = float(
            np.sqrt(np.sum(np.square(frequencies - centroid) * power) / total_power)
        )
        rolloff_index = int(
            np.searchsorted(np.cumsum(power), total_power * 0.85, side="left")
        )
        rolloff = float(frequencies[min(rolloff_index, frequencies.size - 1)])
        positive_power = power[power > 0]
        flatness = (
            float(np.exp(np.mean(np.log(positive_power))) / np.mean(power))
            if positive_power.size
            else 0.0
        )
        dominant_frequency = float(frequencies[int(np.argmax(power))])
    else:
        centroid = bandwidth = rolloff = flatness = dominant_frequency = 0.0

    samples = representation.samples
    signs = np.signbit(samples)
    zero_crossings = (
        float(np.count_nonzero(signs[1:] != signs[:-1]) / (samples.size - 1))
        if samples.size > 1
        else 0.0
    )
    features = {
        "rms": float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))),
        "peak_amplitude": float(np.max(np.abs(samples))),
        "zero_crossing_rate": zero_crossings,
        "duration_seconds": float(representation.audio.duration),
        "sample_rate": float(representation.sample_rate),
        "channel_count": float(representation.audio.metadata["channel_count"]),
        "dominant_frequency_hz": dominant_frequency,
        "spectral_centroid_hz": centroid,
        "spectral_bandwidth_hz": bandwidth,
        "spectral_rolloff_hz": rolloff,
        "spectral_flatness": flatness,
    }
    representation._cache[key] = features
    representation.features = features
    return features


def _wavelet_filter_length(wavelet: str) -> int:
    return int(getattr(pywt, "Wavelet")(wavelet).dec_len)
