"""Reproducible synthetic datasets and separated audio/manifest export."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from wavesearch.synth.export.manifest import save_manifest
from wavesearch.synth.export.wav import save_wav
from wavesearch.synth.generators.adversarial import (
    generate_harmonic_similarity_pair,
    generate_localized_difference_pair,
    generate_phase_variation_pair,
    generate_temporal_structure_pair,
)
from wavesearch.synth.generators.musical import (
    generate_chord,
    generate_instrument_note,
    generate_scale,
)
from wavesearch.synth.generators.noise import NoiseKind, generate_noise
from wavesearch.synth.generators.oscillators import (
    generate_sawtooth,
    generate_sine,
    generate_square,
    generate_triangle,
)
from wavesearch.synth.generators.percussion import (
    generate_hihat,
    generate_kick,
    generate_rhythm,
    generate_snare,
)
from wavesearch.synth.generators.sweeps import (
    generate_linear_sweep,
    generate_logarithmic_sweep,
)
from wavesearch.synth.models import SyntheticAudio
from wavesearch.synth.transformations import resample_audio

AudioTransform = Callable[[SyntheticAudio], SyntheticAudio]


@dataclass(slots=True)
class SyntheticDataset:
    """A collection of generated signals and their reproducibility metadata."""

    dataset_id: str
    seed: int | None
    sample_rate: int
    signals: list[SyntheticAudio] = field(default_factory=list)
    relationships: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_manifest(self) -> dict[str, Any]:
        """Create a schema-versioned manifest with paths relative to its folder."""
        entries = []
        for index, audio in enumerate(self.signals):
            generator = str(audio.metadata.get("generator", "signal"))
            safe_generator = re.sub(r"[^a-zA-Z0-9_-]+", "_", generator).strip("_")
            filename = f"../generated/{safe_generator}_{index:05d}.wav"
            entries.append(
                {
                    "signal_id": audio.signal_id,
                    "filename": filename,
                    "generator": generator,
                    "parameters": audio.metadata.get("parameters", {}),
                    "transformations": audio.metadata.get("transformations", []),
                    "relationships": [
                        relationship
                        for relationship in self.relationships
                        if audio.signal_id in relationship.get("signal_ids", [])
                    ],
                    "sample_rate": audio.sample_rate,
                    "channels": audio.channels,
                    "duration_seconds": audio.duration_seconds,
                }
            )
        return {
            "schema_version": 1,
            "dataset_id": self.dataset_id,
            "seed": self.seed,
            "sample_rate": self.sample_rate,
            "metadata": self.metadata,
            "signals": entries,
            "relationships": self.relationships,
        }

    def export(self, directory: str | Path, subtype: str = "PCM_16") -> Path:
        """Export audio under ``generated/`` and the manifest under ``manifests/``."""
        root = Path(directory)
        audio_directory = root / "generated"
        manifest_path = root / "manifests" / f"{self.dataset_id}.json"
        audio_directory.mkdir(parents=True, exist_ok=True)
        for index, audio in enumerate(self.signals):
            generator = str(audio.metadata.get("generator", "signal"))
            safe_generator = re.sub(r"[^a-zA-Z0-9_-]+", "_", generator).strip("_")
            save_wav(
                audio,
                audio_directory / f"{safe_generator}_{index:05d}.wav",
                subtype=subtype,
            )
        save_manifest(self.to_manifest(), manifest_path)
        return manifest_path


class DatasetBuilder:
    """Build deterministic datasets from the public signal generators."""

    def __init__(
        self,
        seed: int | None = 0,
        sample_rate: int = 44_100,
        dataset_id: str | None = None,
        duration_range: tuple[float, float] = (0.25, 2.0),
        amplitude_range: tuple[float, float] = (0.2, 0.8),
    ) -> None:
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
            raise TypeError("sample_rate must be an integer.")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        if (
            len(duration_range) != 2
            or not all(np.isfinite(value) for value in duration_range)
            or duration_range[0] <= 0
            or duration_range[1] < duration_range[0]
        ):
            raise ValueError("duration_range must contain positive ordered values.")
        if (
            len(amplitude_range) != 2
            or not all(np.isfinite(value) for value in amplitude_range)
            or amplitude_range[0] < 0
            or amplitude_range[1] > 1
            or amplitude_range[1] < amplitude_range[0]
        ):
            raise ValueError("amplitude_range must be ordered within [0, 1].")
        self.seed = seed
        self.sample_rate = sample_rate
        self.dataset_id = (
            dataset_id or f"synthetic_seed_{seed if seed is not None else 'random'}"
        )
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", self.dataset_id):
            raise ValueError(
                "dataset_id must contain only letters, digits, '_' or '-'."
            )
        self.duration_range = duration_range
        self.amplitude_range = amplitude_range
        self._rng = np.random.default_rng(seed)
        self._signals: list[SyntheticAudio] = []
        self._relationships: list[dict[str, Any]] = []
        self._transforms: list[AudioTransform] = []

    def with_transformations(
        self, transformations: Sequence[AudioTransform]
    ) -> DatasetBuilder:
        """Apply each supplied transformation to subsequently generated signals."""
        self._transforms = list(transformations)
        return self

    def add_basic_signals(self, count: int = 100) -> DatasetBuilder:
        """Append a balanced, seeded selection of oscillators, noise, and sweeps."""
        self._validate_count(count)
        kinds = (
            "sine",
            "square",
            "triangle",
            "sawtooth",
            "white_noise",
            "pink_noise",
            "brown_noise",
            "linear_sweep",
            "logarithmic_sweep",
        )
        noise_kinds: dict[str, NoiseKind] = {
            "white_noise": "white",
            "pink_noise": "pink",
            "brown_noise": "brown",
        }
        for index in range(count):
            duration = self._uniform(self.duration_range)
            amplitude = self._uniform(self.amplitude_range)
            seed = self._next_seed()
            kind = kinds[index % len(kinds)]
            if kind in ("white_noise", "pink_noise", "brown_noise"):
                audio = generate_noise(
                    noise_kinds[kind],
                    duration,
                    amplitude,
                    sample_rate=self.sample_rate,
                    seed=seed,
                )
            elif kind in ("linear_sweep", "logarithmic_sweep"):
                low = 40.0
                high = min(self.sample_rate * 0.4, 8_000.0)
                start = self._uniform((low, high / 2))
                end = self._uniform((start * 1.1, high))
                generator = (
                    generate_linear_sweep
                    if kind == "linear_sweep"
                    else generate_logarithmic_sweep
                )
                audio = generator(
                    start,
                    end,
                    duration,
                    amplitude,
                    sample_rate=self.sample_rate,
                    seed=seed,
                )
            else:
                frequency = self._uniform((40, min(self.sample_rate * 0.4, 2_000)))
                generator = {
                    "sine": generate_sine,
                    "square": generate_square,
                    "triangle": generate_triangle,
                    "sawtooth": generate_sawtooth,
                }[kind]
                audio = generator(
                    frequency,
                    duration,
                    amplitude,
                    sample_rate=self.sample_rate,
                    seed=seed,
                )
            self._append(audio)
        return self

    def add_musical_signals(self, count: int = 100) -> DatasetBuilder:
        """Append seeded scales, chords, and instrument-like note examples."""
        self._validate_count(count)
        roots = ("C4", "D4", "E4", "F4", "G4", "A4")
        for index in range(count):
            seed = self._next_seed()
            if index % 3 == 2:
                audio = generate_instrument_note(
                    roots[int(self._rng.integers(0, len(roots)))],
                    self._uniform(self.duration_range),
                    instrument=str(
                        self._rng.choice(["piano", "guitar", "flute", "violin"])
                    ),
                    amplitude=self._uniform(self.amplitude_range),
                    sample_rate=self.sample_rate,
                    seed=seed,
                )
            elif index % 3 == 1:
                audio = generate_chord(
                    roots[int(self._rng.integers(0, len(roots)))],
                    chord_type=str(
                        self._rng.choice(["major", "minor", "dominant_seventh"])
                    ),
                    duration_seconds=self._uniform(self.duration_range),
                    amplitude=self._uniform(self.amplitude_range),
                    sample_rate=self.sample_rate,
                    seed=seed,
                )
            else:
                audio = generate_scale(
                    roots[int(self._rng.integers(0, len(roots)))],
                    scale_type=str(
                        self._rng.choice(["major", "natural_minor", "pentatonic_minor"])
                    ),
                    note_duration_seconds=self._uniform((0.08, 0.25)),
                    amplitude=self._uniform(self.amplitude_range),
                    sample_rate=self.sample_rate,
                    seed=seed,
                )
            self._append(audio)
        return self

    def add_percussion_signals(self, count: int = 50) -> DatasetBuilder:
        """Append procedurally generated drum hits and rhythm patterns."""
        self._validate_count(count)
        generators = (generate_kick, generate_snare, generate_hihat, generate_rhythm)
        for index in range(count):
            seed = self._next_seed()
            generator = generators[index % len(generators)]
            if generator is generate_rhythm:
                audio = generate_rhythm(
                    bpm=float(self._rng.integers(80, 151)),
                    bars=1,
                    sample_rate=self.sample_rate,
                    seed=seed,
                )
            else:
                audio = generator(
                    duration_seconds=self._uniform((0.08, 0.8)),
                    amplitude=self._uniform(self.amplitude_range),
                    sample_rate=self.sample_rate,
                    seed=seed,
                )
            self._append(audio)
        return self

    def add_adversarial_pairs(self, count: int = 20) -> DatasetBuilder:
        """Append reproducible signal pairs and record their relationships."""
        self._validate_count(count)
        pair_generators = (
            generate_temporal_structure_pair,
            generate_localized_difference_pair,
            generate_phase_variation_pair,
            generate_harmonic_similarity_pair,
        )
        for index in range(count):
            seed = self._next_seed()
            duration = self._uniform((1.0, 2.0))
            generator = pair_generators[index % len(pair_generators)]
            if generator is generate_localized_difference_pair:
                pair = generator(
                    sample_rate=self.sample_rate,
                    duration_seconds=duration,
                    difference_start_seconds=duration * 0.4,
                )
            else:
                pair = generator(
                    sample_rate=self.sample_rate, duration_seconds=duration
                )
            pair.construction_parameters["dataset_seed"] = seed
            signal_a = self._append(pair.signal_a)
            signal_b = self._append(pair.signal_b)
            relationship = pair.to_manifest()
            relationship["signal_ids"] = [signal_a.signal_id, signal_b.signal_id]
            self._relationships.append(relationship)
        return self

    def build(self) -> SyntheticDataset:
        """Return the dataset assembled so far."""
        return SyntheticDataset(
            dataset_id=self.dataset_id,
            seed=self.seed,
            sample_rate=self.sample_rate,
            signals=list(self._signals),
            relationships=list(self._relationships),
            metadata={
                "duration_range": list(self.duration_range),
                "amplitude_range": list(self.amplitude_range),
                "generator": "wavesearch.synth.DatasetBuilder",
            },
        )

    def _append(self, audio: SyntheticAudio) -> SyntheticAudio:
        if audio.sample_rate != self.sample_rate:
            audio = resample_audio(audio, self.sample_rate)
        for transformation in self._transforms:
            audio = transformation(audio)
        self._signals.append(audio)
        return audio

    @staticmethod
    def _validate_count(count: int) -> None:
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("count must be a non-negative integer.")

    def _next_seed(self) -> int:
        return int(self._rng.integers(0, 2**32))

    def _uniform(self, bounds: tuple[float, float]) -> float:
        return float(self._rng.uniform(bounds[0], bounds[1]))
