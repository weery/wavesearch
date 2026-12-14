"""Constructive adversarial signal pairs for similarity-index experiments."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from wavesearch.synth.generators.base import make_audio, validate_duration
from wavesearch.synth.generators.musical import generate_harmonic_tone
from wavesearch.synth.models import SyntheticAudio


@dataclass(slots=True)
class AdversarialPair:
    """Two signals plus explicit construction and comparison expectations."""

    signal_a: SyntheticAudio
    signal_b: SyntheticAudio
    relationship: str
    construction_parameters: dict[str, Any]
    expected_similarities: list[str]
    expected_differences: list[str]

    def to_manifest(self) -> dict[str, Any]:
        """Return a JSON-compatible description of the pair relationship."""
        return {
            "relationship": self.relationship,
            "signal_ids": [self.signal_a.signal_id, self.signal_b.signal_id],
            "construction_parameters": self.construction_parameters,
            "expected_similarities": self.expected_similarities,
            "expected_differences": self.expected_differences,
        }


def _pair(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    *,
    sample_rate: int,
    relationship: str,
    parameters: dict[str, Any],
    similar: list[str],
    different: list[str],
) -> AdversarialPair:
    meta = {
        "generator": "adversarial_pair",
        "relationship": relationship,
        "parameters": parameters,
        "expected_similarities": similar,
        "expected_differences": different,
    }
    return AdversarialPair(
        make_audio(samples_a, sample_rate=sample_rate, metadata={**meta, "side": "a"}),
        make_audio(samples_b, sample_rate=sample_rate, metadata={**meta, "side": "b"}),
        relationship,
        parameters,
        similar,
        different,
    )


def generate_temporal_structure_pair(
    duration_seconds: float = 2.0,
    sample_rate: int = 44_100,
    frequencies_hz: tuple[float, float] = (440.0, 880.0),
    amplitude: float = 0.5,
) -> AdversarialPair:
    """Reorder equal-duration tone blocks while preserving their band energies."""
    frame_count = validate_duration(duration_seconds, sample_rate)
    if frame_count < 8:
        raise ValueError("duration_seconds must provide at least 8 samples.")
    if duration_seconds < 0.1:
        raise ValueError("duration_seconds must be at least 0.1 seconds.")
    if len(frequencies_hz) != 2 or any(
        frequency <= 0 or frequency >= sample_rate / 2 for frequency in frequencies_hz
    ):
        raise ValueError("Both frequencies must be below Nyquist.")
    if not 0 <= amplitude <= 1:
        raise ValueError("amplitude must be between 0 and 1.")
    segment_count = 4
    boundaries = np.linspace(0, frame_count, segment_count + 1, dtype=int)
    order_a = (0, 1, 0, 1)
    order_b = (1, 0, 1, 0)
    signals = []
    for order in (order_a, order_b):
        result = np.zeros(frame_count, dtype=np.float64)
        for index, tone_index in enumerate(order):
            start, end = boundaries[index : index + 2]
            time = np.arange(end - start) / sample_rate
            result[start:end] = amplitude * np.sin(
                2 * np.pi * frequencies_hz[tone_index] * time
            )
        signals.append(result)
    return _pair(
        *signals,
        sample_rate=sample_rate,
        relationship="same_tone_energy_different_temporal_order",
        parameters={
            "frequencies_hz": list(frequencies_hz),
            "segment_order_a": list(order_a),
            "segment_order_b": list(order_b),
            "duration_seconds": duration_seconds,
            "sample_rate": sample_rate,
        },
        similar=["duration", "overall tone occupancy", "approximate band energy"],
        different=["temporal order of frequency segments"],
    )


def generate_localized_difference_pair(
    duration_seconds: float = 2.0,
    sample_rate: int = 44_100,
    difference_start_seconds: float = 0.9,
    difference_duration_seconds: float = 0.05,
    base_frequency_hz: float = 440.0,
    difference_frequency_hz: float = 1_000.0,
) -> AdversarialPair:
    """Create signals differing only in a specified short time interval."""
    frame_count = validate_duration(duration_seconds, sample_rate)
    start = int(round(difference_start_seconds * sample_rate))
    length = int(round(difference_duration_seconds * sample_rate))
    if start < 0 or length <= 0 or start + length > frame_count:
        raise ValueError("The localized difference must fit inside the signal.")
    if not 0 < base_frequency_hz < sample_rate / 2:
        raise ValueError("base_frequency_hz must be below Nyquist.")
    if not 0 < difference_frequency_hz < sample_rate / 2:
        raise ValueError("difference_frequency_hz must be below Nyquist.")
    times = np.arange(frame_count) / sample_rate
    first = 0.5 * np.sin(2 * np.pi * base_frequency_hz * times)
    second = first.copy()
    local_times = np.arange(length) / sample_rate
    second[start : start + length] += 0.2 * np.sin(
        2 * np.pi * difference_frequency_hz * local_times
    )
    peak = max(float(np.max(np.abs(first))), float(np.max(np.abs(second))), 1.0)
    first /= peak
    second /= peak
    return _pair(
        first,
        second,
        sample_rate=sample_rate,
        relationship="localized_difference",
        parameters={
            "duration_seconds": duration_seconds,
            "difference_start_seconds": difference_start_seconds,
            "difference_duration_seconds": difference_duration_seconds,
            "base_frequency_hz": base_frequency_hz,
            "difference_frequency_hz": difference_frequency_hz,
        },
        similar=["all samples outside the localized interval"],
        different=["samples inside the localized interval"],
    )


def generate_phase_variation_pair(
    duration_seconds: float = 1.0,
    sample_rate: int = 44_100,
    frequency_bins: tuple[int, ...] = (8, 15, 23),
    amplitude: float = 0.25,
) -> AdversarialPair:
    """Generate Fourier-bin tones with equal magnitude spectra and varied phase."""
    frame_count = validate_duration(duration_seconds, sample_rate)
    if not frequency_bins or any(
        index <= 0 or index >= frame_count // 2 for index in frequency_bins
    ):
        raise ValueError("frequency_bins must be positive and below Nyquist.")
    if not 0 <= amplitude <= 1:
        raise ValueError("amplitude must be between 0 and 1.")
    times = np.arange(frame_count)
    samples_a = np.zeros(frame_count, dtype=np.float64)
    samples_b = np.zeros(frame_count, dtype=np.float64)
    for index in frequency_bins:
        phase = 2 * np.pi * index * times / frame_count
        samples_a += amplitude * np.sin(phase)
        samples_b += amplitude * np.sin(phase + np.pi / 2)
    peak = max(float(np.max(np.abs(samples_a))), float(np.max(np.abs(samples_b))), 1.0)
    samples_a /= peak
    samples_b /= peak
    return _pair(
        samples_a,
        samples_b,
        sample_rate=sample_rate,
        relationship="same_magnitude_spectrum_different_phase",
        parameters={
            "duration_seconds": duration_seconds,
            "frequency_bins": list(frequency_bins),
            "amplitude": amplitude,
        },
        similar=["magnitude spectrum at configured Fourier bins"],
        different=["phase arrangement and time-domain waveform"],
    )


def generate_harmonic_similarity_pair(
    duration_seconds: float = 2.0,
    sample_rate: int = 44_100,
    fundamental_a_hz: float = 220.0,
    amplitude: float = 0.6,
) -> AdversarialPair:
    """Compare harmonically aligned tones with a weak lower fundamental."""
    fundamental_b = fundamental_a_hz / 2
    if fundamental_a_hz <= 0 or fundamental_a_hz * 3 >= sample_rate / 2:
        raise ValueError("The requested harmonics must remain below Nyquist.")
    first = generate_harmonic_tone(
        fundamental_a_hz,
        duration_seconds,
        {1: 1.0, 2: 0.7, 3: 0.45},
        amplitude=amplitude,
        sample_rate=sample_rate,
    )
    second = generate_harmonic_tone(
        fundamental_b,
        duration_seconds,
        {1: 0.04, 2: 1.0, 4: 0.7, 6: 0.45},
        amplitude=amplitude,
        sample_rate=sample_rate,
    )
    return _pair(
        first.samples[:, 0],
        second.samples[:, 0],
        sample_rate=sample_rate,
        relationship="similar_harmonics_different_fundamental",
        parameters={
            "fundamental_a_hz": fundamental_a_hz,
            "fundamental_b_hz": fundamental_b,
            "amplitude": amplitude,
            "harmonic_levels_a": {"1": 1.0, "2": 0.7, "3": 0.45},
            "harmonic_levels_b": {"1": 0.04, "2": 1.0, "4": 0.7, "6": 0.45},
        },
        similar=["dominant spectral peaks at shared harmonic frequencies"],
        different=["fundamental frequency and weak subharmonic energy"],
    )


def generate_wavelet_collision_candidates(
    count: int = 4,
    duration_seconds: float = 1.0,
    sample_rate: int = 44_100,
    seed: int | None = 0,
) -> list[AdversarialPair]:
    """Generate phase-varied candidates for caller-defined wavelet features.

    Candidate generation does not guarantee collisions. The feature
    representation and acceptance threshold must be supplied during evaluation.
    """
    if count < 1:
        raise ValueError("count must be positive.")
    rng = np.random.default_rng(seed)
    frame_count = validate_duration(duration_seconds, sample_rate)
    if frame_count < 16:
        raise ValueError("duration_seconds must provide at least 16 samples.")
    pairs = []
    for candidate in range(count):
        available_bins = np.arange(2, min(frame_count // 2, 64))
        bins = tuple(
            sorted(
                int(value)
                for value in rng.choice(
                    available_bins, size=min(3, len(available_bins)), replace=False
                )
            )
        )
        pair = generate_phase_variation_pair(
            duration_seconds,
            sample_rate,
            frequency_bins=bins,
        )
        pair.relationship = "wavelet_collision_candidate"
        pair.construction_parameters.update(
            {"candidate_index": candidate, "seed": seed}
        )
        pairs.append(pair)
    return pairs


def evaluate_wavelet_collision_candidate(
    pair: AdversarialPair,
    feature_extractor: Callable[[SyntheticAudio], np.ndarray],
    tolerance: float,
) -> dict[str, float | bool]:
    """Compare caller-provided feature vectors without claiming equivalence."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative.")
    features_a = np.asarray(feature_extractor(pair.signal_a), dtype=np.float64)
    features_b = np.asarray(feature_extractor(pair.signal_b), dtype=np.float64)
    if features_a.shape != features_b.shape:
        raise ValueError("Feature vectors must have matching shapes.")
    if not np.isfinite(features_a).all() or not np.isfinite(features_b).all():
        raise ValueError("Feature vectors must be finite.")
    distance = float(np.linalg.norm(features_a - features_b))
    return {"feature_distance": distance, "within_tolerance": distance <= tolerance}
