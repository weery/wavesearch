"""Reproducible signals and pairwise reports for the similarity proof of concept."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np

from wavesearch.similarity.models import InMemoryDataset, SimilarityResult
from wavesearch.similarity.similarity import compare_all
from wavesearch.synth import generate_instrument_note, generate_sine
from wavesearch.synth.models import SyntheticAudio

_MELODY_NOTES = (60, 62, 64, 67, 64, 62, 60)


def build_example_dataset(sample_rate: int = 8_000) -> InMemoryDataset:
    """Create the ten deterministic relationships described in GOAL.md."""
    sine = _with_relationship(
        generate_sine(440, 1, sample_rate=sample_rate, amplitude=0.8, seed=10),
        "reference 440 Hz sine wave",
    )
    rng = np.random.default_rng(42)
    noisy_sine = SyntheticAudio(
        sine.samples + rng.normal(0, 0.02, sine.samples.shape),
        sample_rate,
        metadata={
            **sine.metadata,
            "known_relationship": "noisy copy of sine_440",
        },
    )

    piano_melody = _make_melody(
        _MELODY_NOTES,
        0.16,
        "piano",
        sample_rate,
        relationship="reference C-major melody",
    )
    transposed_melody = _make_melody(
        tuple(note + 2 for note in _MELODY_NOTES),
        0.16,
        "piano",
        sample_rate,
        relationship="reference melody transposed by two semitones",
    )
    slower_melody = _make_melody(
        _MELODY_NOTES,
        0.24,
        "piano",
        sample_rate,
        relationship="same melody at a slower tempo",
    )
    different_melody = _make_melody(
        (60, 65, 63, 69, 67, 72, 59),
        0.16,
        "piano",
        sample_rate,
        relationship="different melody with matched RMS",
    )
    reference_rms = piano_melody.rms
    different_rms = different_melody.rms
    if different_rms:
        different_melody = SyntheticAudio(
            different_melody.samples * (reference_rms / different_rms),
            sample_rate,
            metadata=different_melody.metadata,
        )

    signals = (
        ("sine_440", sine),
        ("sine_440_quieter", _scaled_copy(sine, 0.2, "volume-adjusted copy")),
        ("sine_440_noisy", noisy_sine),
        (
            "piano_a4",
            _with_relationship(
                generate_instrument_note("A4", 0.6, "piano", sample_rate=sample_rate),
                "A4 pitch played with a piano-like timbre",
            ),
        ),
        (
            "guitar_a4",
            _with_relationship(
                generate_instrument_note("A4", 0.6, "guitar", sample_rate=sample_rate),
                "same A4 pitch as piano_a4 with a guitar-like timbre",
            ),
        ),
        (
            "piano_a5",
            _with_relationship(
                generate_instrument_note("A5", 0.6, "piano", sample_rate=sample_rate),
                "one octave above piano_a4",
            ),
        ),
        ("piano_c_major_melody", piano_melody),
        ("c_major_melody_transposed", transposed_melody),
        ("c_major_melody_slow", slower_melody),
        ("different_melody", different_melody),
    )
    dataset = InMemoryDataset()
    for name, audio in signals:
        dataset.add_signal(audio, name=name)
    return dataset


def compare_dataset(
    dataset: InMemoryDataset,
) -> dict[str, list[SimilarityResult]]:
    """Compare every unique pair in all modes and sort each mode's scores."""
    results: dict[str, list[SimilarityResult]] = {
        "exact": [],
        "structural": [],
        "musical": [],
    }
    for first, second in combinations(dataset.representations, 2):
        for mode, result in compare_all(first, second).items():
            results[mode].append(result)
    for mode_results in results.values():
        mode_results.sort(key=lambda result: result.score, reverse=True)
    return results


def format_comparison_report(
    results: dict[str, list[SimilarityResult]],
    *,
    top_n: int = 5,
) -> str:
    """Format all pair scores and the highest scoring pairs for each mode."""
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")
    lines: list[str] = []
    for mode, mode_results in results.items():
        lines.append(f"{mode.title()} similarity")
        lines.append("score   signal A                         signal B")
        lines.append("-" * 72)
        for result in mode_results:
            lines.append(
                f"{result.score:0.4f}  "
                f"{result.signal_a_name:<31} {result.signal_b_name}"
            )
        lines.append(f"Top {min(top_n, len(mode_results))} pairs:")
        for result in mode_results[:top_n]:
            lines.append(
                f"  {result.signal_a_name} <-> {result.signal_b_name}: "
                f"{result.score:0.4f}"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def _scaled_copy(
    audio: SyntheticAudio, scale: float, relationship: str
) -> SyntheticAudio:
    return SyntheticAudio(
        audio.samples * scale,
        audio.sample_rate,
        metadata={
            **audio.metadata,
            "known_relationship": relationship,
        },
    )


def _with_relationship(audio: SyntheticAudio, relationship: str) -> SyntheticAudio:
    return SyntheticAudio(
        audio.samples,
        audio.sample_rate,
        metadata={
            **audio.metadata,
            "known_relationship": relationship,
        },
    )


def _make_melody(
    notes: tuple[int, ...],
    note_duration_seconds: float,
    instrument: str,
    sample_rate: int,
    *,
    relationship: str,
) -> SyntheticAudio:
    clips = [
        generate_instrument_note(
            note,
            note_duration_seconds,
            instrument,
            amplitude=0.65,
            sample_rate=sample_rate,
            seed=0,
        )
        for note in notes
    ]
    samples = np.concatenate([clip.samples[:, 0] for clip in clips])
    melody: dict[str, Any] = {
        "midi_notes": list(notes),
        "onsets_seconds": [
            index * note_duration_seconds for index in range(len(notes))
        ],
        "durations_seconds": [note_duration_seconds] * len(notes),
    }
    return SyntheticAudio(
        samples,
        sample_rate,
        metadata={
            "generator": "similarity_melody",
            "instrument": instrument,
            "melody": melody,
            "known_relationship": relationship,
        },
    )
