"""Seeded, deliberately simple musical passage generation."""

from typing import Mapping

import numpy as np

from wavesearch.synth.generators.base import validate_duration
from wavesearch.synth.generators.musical import generate_chord, generate_note
from wavesearch.synth.generators.percussion import generate_rhythm
from wavesearch.synth.models import SyntheticAudio


def generate_composition(
    duration_seconds: float = 8.0,
    bpm: float = 100.0,
    complexity: float = 0.5,
    layer_volumes: Mapping[str, float] | None = None,
    sample_rate: int = 44_100,
    seed: int | None = 0,
) -> SyntheticAudio:
    """Generate a reproducible passage from melody, chords, bass, and drums."""
    frame_count = validate_duration(duration_seconds, sample_rate)
    if not np.isfinite(bpm) or bpm <= 0:
        raise ValueError("bpm must be finite and positive.")
    if not 0 <= complexity <= 1:
        raise ValueError("complexity must be between 0 and 1.")
    volumes = {"melody": 0.24, "chords": 0.2, "bass": 0.28, "percussion": 0.32}
    if layer_volumes is not None:
        unknown_layers = set(layer_volumes) - set(volumes)
        if unknown_layers:
            raise ValueError(f"Unknown composition layers: {sorted(unknown_layers)}")
        volumes.update(layer_volumes)
    for layer, volume in volumes.items():
        if not np.isfinite(volume) or not 0 <= volume <= 1:
            raise ValueError(f"Volume for {layer} must be between 0 and 1.")

    rng = np.random.default_rng(seed)
    beat_seconds = 60 / bpm
    beat_count = int(np.ceil(duration_seconds / beat_seconds))
    layers = {
        name: np.zeros(frame_count, dtype=np.float64)
        for name in ("melody", "chords", "bass", "percussion")
    }
    scale = np.array([60, 62, 64, 67, 69, 72], dtype=int)

    for beat in range(beat_count):
        onset = int(round(beat * beat_seconds * sample_rate))
        if onset >= frame_count:
            break
        note_length = min(
            beat_seconds * (0.5 + complexity * 0.5),
            duration_seconds - beat * beat_seconds,
        )
        if note_length <= 0:
            continue
        melody_note = int(rng.choice(scale)) + (12 if rng.random() < 0.25 else 0)
        melody = generate_note(
            melody_note,
            note_length,
            amplitude=1.0,
            sample_rate=sample_rate,
            seed=seed,
        )
        _mix_at(layers["melody"], melody.samples[:, 0], onset)

        if beat % 2 == 0:
            chord = generate_chord(
                int(rng.choice([48, 50, 53])),
                chord_type=str(rng.choice(["major", "minor"])),
                duration_seconds=min(
                    beat_seconds * 2, duration_seconds - beat * beat_seconds
                ),
                amplitude=1.0,
                sample_rate=sample_rate,
                seed=seed,
            )
            _mix_at(layers["chords"], chord.samples[:, 0], onset)
        bass = generate_note(
            int(rng.choice([36, 41, 43])),
            min(beat_seconds * 0.9, duration_seconds - beat * beat_seconds),
            amplitude=1.0,
            sample_rate=sample_rate,
            seed=seed,
        )
        _mix_at(layers["bass"], bass.samples[:, 0], onset)

    bars = max(1, int(np.ceil(duration_seconds / (beat_seconds * 4))))
    percussion = generate_rhythm(
        bpm=bpm,
        bars=bars,
        sample_rate=sample_rate,
        seed=seed,
    )
    _mix_at(layers["percussion"], percussion.samples[:, 0], 0)

    mix = np.zeros(frame_count, dtype=np.float64)
    for name, layer in layers.items():
        mix += layer * volumes[name]
    peak = float(np.max(np.abs(mix)))
    limiter_gain = 1.0 if peak <= 1 else 1 / peak
    mix *= limiter_gain
    return SyntheticAudio(
        mix,
        sample_rate,
        metadata={
            "generator": "composition",
            "parameters": {
                "duration_seconds": duration_seconds,
                "bpm": bpm,
                "complexity": complexity,
                "layer_volumes": volumes,
                "sample_rate": sample_rate,
                "seed": seed,
            },
            "limiter_gain": limiter_gain,
        },
    )


def _mix_at(destination: np.ndarray, source: np.ndarray, onset: int) -> None:
    end = min(destination.size, onset + source.size)
    if end > onset:
        destination[onset:end] += source[: end - onset]
