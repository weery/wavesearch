"""Explainable exact, structural, and musical similarity calculations."""

from __future__ import annotations

from collections.abc import Mapping
from math import exp, log2
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import signal

from wavesearch.similarity.models import (
    AudioInput,
    AudioRepresentation,
    SimilarityResult,
    WaveRepresentation,
)
from wavesearch.similarity.representations import (
    compute_dwt,
    compute_dwt_energy,
    compute_frequency_band_energy,
    compute_stft,
    create_representation,
    to_audio_representation,
)
from wavesearch.synth import resample_audio
from wavesearch.synth.models import SyntheticAudio

_DEFAULT_MUSICAL_WEIGHTS = {
    "intervals": 0.35,
    "contour": 0.2,
    "rhythm": 0.25,
    "pitch": 0.2,
}


def compare_exact(
    signal_a: AudioInput,
    signal_b: AudioInput,
    *,
    align_time: bool = True,
) -> SimilarityResult:
    """Compare recordings by waveform correlation, DWT, and STFT."""
    first, second = _common_sample_rate(signal_a, signal_b)
    first_rep = create_representation(first)
    second_rep = create_representation(second)
    waveform_score = _waveform_correlation(
        first.samples, second.samples, align_time=align_time
    )
    dwt_score = _vector_similarity(
        _flatten(compute_dwt(first_rep)),
        _flatten(compute_dwt(second_rep)),
    )
    first_stft = compute_stft(first_rep)[2]
    second_stft = compute_stft(second_rep)[2]
    spectrogram_score = _matrix_similarity(first_stft, second_stft)
    components = {
        "waveform_correlation": waveform_score,
        "wavelet_coefficients": dwt_score,
        "spectrogram": spectrogram_score,
    }
    return _result(
        first_rep,
        second_rep,
        "exact",
        components,
        0.5 * waveform_score + 0.25 * dwt_score + 0.25 * spectrogram_score,
        "Waveform correlation can optionally align a small time offset.",
    )


def compare_structural(
    signal_a: AudioInput,
    signal_b: AudioInput,
) -> SimilarityResult:
    """Compare global spectral/wavelet structure and temporal energy patterns."""
    first, second = _common_sample_rate(signal_a, signal_b)
    first_rep = create_representation(first)
    second_rep = create_representation(second)
    dwt_energy = _vector_similarity(
        compute_dwt_energy(first_rep), compute_dwt_energy(second_rep)
    )
    dwt_statistics = _vector_similarity(
        _dwt_statistics(compute_dwt(first_rep)),
        _dwt_statistics(compute_dwt(second_rep)),
    )
    first_spectrum = np.mean(np.square(compute_stft(first_rep)[2]), axis=1)
    second_spectrum = np.mean(np.square(compute_stft(second_rep)[2]), axis=1)
    spectral_distribution = _vector_similarity(first_spectrum, second_spectrum)
    band_energy = _vector_similarity(
        compute_frequency_band_energy(first_rep),
        compute_frequency_band_energy(second_rep),
    )
    temporal_energy = _vector_similarity(
        _temporal_energy_profile(first.samples),
        _temporal_energy_profile(second.samples),
    )
    components = {
        "wavelet_energy": dwt_energy,
        "wavelet_statistics": dwt_statistics,
        "spectral_distribution": spectral_distribution,
        "frequency_band_energy": band_energy,
        "temporal_energy": temporal_energy,
    }
    global_score = (
        0.3 * dwt_energy
        + 0.2 * dwt_statistics
        + 0.3 * spectral_distribution
        + 0.2 * band_energy
    )
    score = 0.3 * global_score + 0.7 * temporal_energy
    return _result(
        first_rep,
        second_rep,
        "structural",
        components,
        score,
        "Temporal energy is weighted separately so global spectra alone do not "
        "determine structural similarity.",
    )


def compare_musical(
    signal_a: AudioInput,
    signal_b: AudioInput,
    *,
    transposition_invariant: bool = True,
    octave_invariant: bool = True,
    weights: Mapping[str, float] | None = None,
) -> SimilarityResult:
    """Compare monophonic note intervals, contour, rhythm, and pitch register."""
    first_rep = create_representation(signal_a)
    second_rep = create_representation(signal_b)
    first_melody = _extract_melody(first_rep)
    second_melody = _extract_melody(second_rep)

    intervals_score = _sequence_similarity(
        np.diff(first_melody[0]), np.diff(second_melody[0]), scale=6
    )
    contour_score = _sequence_similarity(
        np.sign(np.diff(first_melody[0])),
        np.sign(np.diff(second_melody[0])),
        scale=1,
        exact=True,
    )
    rhythm_score = _rhythm_similarity(first_melody, second_melody)
    pitch_score = _pitch_similarity(
        first_melody[0],
        second_melody[0],
        transposition_invariant=transposition_invariant,
        octave_invariant=octave_invariant,
    )
    components = {
        "intervals": intervals_score,
        "contour": contour_score,
        "rhythm": rhythm_score,
        "pitch": pitch_score,
    }
    selected_weights = _normalize_weights(weights)
    score = sum(components[name] * weight for name, weight in selected_weights.items())
    return _result(
        first_rep,
        second_rep,
        "musical",
        components,
        score,
        "Pitch extraction is intended for simple monophonic signals; it is not "
        "a polyphonic transcription system.",
    )


def compare_all(
    signal_a: AudioInput,
    signal_b: AudioInput,
) -> dict[str, SimilarityResult]:
    """Return all three explainable comparison modes for a pair of signals."""
    return {
        "exact": compare_exact(signal_a, signal_b),
        "structural": compare_structural(signal_a, signal_b),
        "musical": compare_musical(signal_a, signal_b),
    }


def _common_sample_rate(
    signal_a: AudioInput, signal_b: AudioInput
) -> tuple[AudioRepresentation, AudioRepresentation]:
    first = to_audio_representation(signal_a)
    second = to_audio_representation(signal_b)
    target_rate = min(first.sample_rate, second.sample_rate)
    return (
        _resample_representation(first, target_rate),
        _resample_representation(second, target_rate),
    )


def _resample_representation(
    audio: AudioRepresentation, target_rate: int
) -> AudioRepresentation:
    if audio.sample_rate == target_rate:
        return audio
    converted = resample_audio(
        SyntheticAudio(audio.samples, audio.sample_rate, metadata=audio.metadata),
        target_rate,
    )
    return AudioRepresentation(
        audio.name,
        np.asarray(converted.samples, dtype=np.float64),
        target_rate,
        metadata=audio.metadata,
    )


def _waveform_correlation(
    samples_a: NDArray[np.float64],
    samples_b: NDArray[np.float64],
    *,
    align_time: bool,
) -> float:
    first = samples_a - np.mean(samples_a)
    second = samples_b - np.mean(samples_b)
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator == 0:
        return float(np.linalg.norm(samples_a) == np.linalg.norm(samples_b) == 0)
    if align_time:
        correlations = signal.correlate(first, second, mode="full", method="fft")
        score = float(np.max(correlations) / denominator)
    else:
        score = _vector_similarity(first, second)
    return float(np.clip(score, 0, 1))


def _flatten(coefficients: tuple[NDArray[np.float64], ...]) -> NDArray[np.float64]:
    return np.concatenate(coefficients)


def _dwt_statistics(
    coefficients: tuple[NDArray[np.float64], ...],
) -> NDArray[np.float64]:
    return np.asarray(
        [
            value
            for block in coefficients
            for value in (
                float(np.mean(np.abs(block))),
                float(np.std(block)),
                float(np.max(np.abs(block))),
            )
        ],
        dtype=np.float64,
    )


def _temporal_energy_profile(
    samples: NDArray[np.float64], bins: int = 64
) -> NDArray[np.float64]:
    chunks = np.array_split(samples, min(bins, samples.size))
    profile = np.asarray(
        [
            np.sqrt(np.mean(np.square(chunk, dtype=np.float64)))
            for chunk in chunks
            if chunk.size
        ],
        dtype=np.float64,
    )
    return profile


def _vector_similarity(values_a: Any, values_b: Any) -> float:
    first = np.asarray(values_a, dtype=np.float64).ravel()
    second = np.asarray(values_b, dtype=np.float64).ravel()
    if first.size == 0 or second.size == 0:
        return 0.0
    length = max(first.size, second.size)
    first = _resize_vector(first, length)
    second = _resize_vector(second, length)
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator == 0:
        return float(np.linalg.norm(first) == np.linalg.norm(second) == 0)
    return float(np.clip(np.dot(first, second) / denominator, 0, 1))


def _resize_vector(values: NDArray[np.float64], length: int) -> NDArray[np.float64]:
    if values.size == length:
        return values
    if values.size == 1:
        return np.full(length, values[0], dtype=np.float64)
    return np.interp(
        np.linspace(0, values.size - 1, length),
        np.arange(values.size),
        values,
    )


def _matrix_similarity(
    matrix_a: NDArray[np.float64], matrix_b: NDArray[np.float64]
) -> float:
    first = _resize_matrix(matrix_a, (64, 64))
    second = _resize_matrix(matrix_b, (64, 64))
    return _vector_similarity(first, second)


def _resize_matrix(
    matrix: NDArray[np.float64], shape: tuple[int, int]
) -> NDArray[np.float64]:
    along_frequency = np.vstack([_resize_vector(row, shape[1]) for row in matrix])
    return np.column_stack(
        [
            _resize_vector(along_frequency[:, column], shape[0])
            for column in range(shape[1])
        ]
    )


def _sequence_similarity(
    values_a: NDArray[np.float64],
    values_b: NDArray[np.float64],
    *,
    scale: float,
    exact: bool = False,
) -> float:
    if values_a.size == 0 or values_b.size == 0:
        return float(values_a.size == values_b.size)
    length = max(values_a.size, values_b.size)
    first = _resize_vector(values_a, length)
    second = _resize_vector(values_b, length)
    if exact:
        return float(np.mean(first == second))
    return float(exp(-float(np.mean(np.abs(first - second))) / scale))


def _extract_melody(
    representation: WaveRepresentation,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    metadata = representation.audio.metadata
    melody = metadata.get("melody")
    if isinstance(melody, dict):
        notes = np.asarray(melody.get("midi_notes", []), dtype=np.float64)
        onsets = np.asarray(melody.get("onsets_seconds", []), dtype=np.float64)
        durations = np.asarray(melody.get("durations_seconds", []), dtype=np.float64)
        if notes.size and notes.size == onsets.size == durations.size:
            return notes, onsets, durations

    parameters = metadata.get("parameters")
    if isinstance(parameters, dict):
        if "note" in parameters:
            midi_note = _midi_number(parameters["note"])
            return (
                np.asarray([midi_note]),
                np.asarray([0.0]),
                np.asarray([representation.audio.duration]),
            )
        midi_notes = parameters.get("midi_notes")
        duration = parameters.get("note_duration_seconds")
        if isinstance(midi_notes, (list, tuple)) and midi_notes:
            note_values = np.asarray(midi_notes, dtype=np.float64)
            note_duration = float(duration or representation.audio.duration)
            onsets = np.arange(note_values.size, dtype=np.float64) * note_duration
            return note_values, onsets, np.full(note_values.size, note_duration)

    return _estimate_melody(representation)


def _midi_number(note: Any) -> float:
    from wavesearch.synth import note_to_frequency

    frequency = note_to_frequency(note)
    return float(round(69 + 12 * log2(frequency / 440)))


def _estimate_melody(
    representation: WaveRepresentation,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    samples = representation.samples
    sample_rate = representation.sample_rate
    frame_length = min(samples.size, max(256, int(sample_rate * 0.16)))
    hop_length = max(1, int(sample_rate * 0.04))
    pitches: list[int | None] = []
    starts = list(range(0, max(1, samples.size - frame_length + 1), hop_length))
    if not starts:
        starts = [0]
    for start in starts:
        frame = samples[start : start + frame_length]
        if frame.size < frame_length:
            frame = np.pad(frame, (0, frame_length - frame.size))
        frame = frame - np.mean(frame)
        if float(np.sqrt(np.mean(np.square(frame)))) < 1e-5:
            pitches.append(None)
            continue
        windowed = frame * np.hanning(frame.size)
        autocorrelation = signal.correlate(
            windowed, windowed, mode="full", method="fft"
        )[frame.size - 1 :]
        min_lag = max(1, int(sample_rate / 1_200))
        max_lag = min(frame.size - 1, int(sample_rate / 50))
        if max_lag <= min_lag:
            pitches.append(None)
            continue
        offset = int(np.argmax(autocorrelation[min_lag:max_lag]))
        lag = min_lag + offset
        frequency = sample_rate / lag
        pitches.append(int(round(69 + 12 * log2(frequency / 440))))

    events: list[tuple[int, int, int]] = []
    for index, pitch in enumerate(pitches):
        if pitch is None:
            continue
        if events and events[-1][0] == pitch:
            previous_pitch, start_index, _ = events[-1]
            events[-1] = (previous_pitch, start_index, index + 1)
        else:
            events.append((pitch, index, index + 1))
    if not events:
        return (
            np.asarray([], dtype=np.float64),
            np.asarray([], dtype=np.float64),
            np.asarray([], dtype=np.float64),
        )
    notes = np.asarray([event[0] for event in events], dtype=np.float64)
    onsets = np.asarray([event[1] * hop_length / sample_rate for event in events])
    durations = np.asarray(
        [max(1, event[2] - event[1]) * hop_length / sample_rate for event in events]
    )
    return notes, onsets, durations


def _rhythm_similarity(
    melody_a: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    melody_b: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
) -> float:
    durations_a, durations_b = melody_a[2], melody_b[2]
    if durations_a.size == 0 or durations_b.size == 0:
        return float(durations_a.size == durations_b.size)
    normalized_a = durations_a / np.sum(durations_a)
    normalized_b = durations_b / np.sum(durations_b)
    duration_score = _sequence_similarity(normalized_a, normalized_b, scale=0.25)
    onset_intervals_a = np.diff(melody_a[1])
    onset_intervals_b = np.diff(melody_b[1])
    if onset_intervals_a.size and onset_intervals_b.size:
        onset_intervals_a /= max(float(np.sum(onset_intervals_a)), 1e-12)
        onset_intervals_b /= max(float(np.sum(onset_intervals_b)), 1e-12)
        onset_score = _sequence_similarity(
            onset_intervals_a, onset_intervals_b, scale=0.25
        )
    else:
        onset_score = float(onset_intervals_a.size == onset_intervals_b.size)
    return 0.6 * duration_score + 0.4 * onset_score


def _pitch_similarity(
    notes_a: NDArray[np.float64],
    notes_b: NDArray[np.float64],
    *,
    transposition_invariant: bool,
    octave_invariant: bool,
) -> float:
    if notes_a.size == 0 or notes_b.size == 0:
        return float(notes_a.size == notes_b.size)
    target_length = max(notes_a.size, notes_b.size)
    first = _resize_vector(notes_a, target_length)
    second = _resize_vector(notes_b, target_length)
    offsets = second - first
    if transposition_invariant:
        median_offset = int(round(float(np.median(offsets))))
        candidates = range(-24, 25) if octave_invariant else range(-11, 12)
        shift = min(
            candidates,
            key=lambda value: float(np.mean(np.abs(first + value - second))),
        )
        if octave_invariant and median_offset % 12 == 0:
            shift = median_offset
        pitch_error = float(np.mean(np.abs(first + shift - second)))
    else:
        if octave_invariant:
            pitch_error = float(np.mean(np.abs((first % 12) - (second % 12))))
            pitch_error = min(pitch_error, 12 - pitch_error)
        else:
            pitch_error = float(np.mean(np.abs(first - second)))
    return float(exp(-pitch_error / 6))


def _normalize_weights(weights: Mapping[str, float] | None) -> dict[str, float]:
    selected = dict(_DEFAULT_MUSICAL_WEIGHTS)
    if weights is not None:
        if not weights:
            raise ValueError("weights must not be empty.")
        unknown = set(weights) - set(selected)
        if unknown:
            raise ValueError(f"Unknown musical similarity weights: {sorted(unknown)}")
        selected.update(weights)
    if not selected or any(
        not np.isfinite(value) or value < 0 for value in selected.values()
    ):
        raise ValueError("weights must be finite and non-negative.")
    total = sum(selected.values())
    if total <= 0:
        raise ValueError("weights must have a positive sum.")
    return {name: value / total for name, value in selected.items()}


def _result(
    first: WaveRepresentation,
    second: WaveRepresentation,
    mode: str,
    components: dict[str, float],
    score: float,
    explanation: str,
) -> SimilarityResult:
    return SimilarityResult(
        first.name,
        second.name,
        float(np.clip(score, 0, 1)),
        components,
        mode,
        explanation,
    )
