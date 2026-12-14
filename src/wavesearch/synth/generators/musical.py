"""Musical notes, scales, chords, arpeggios, and harmonic tones."""

import re
from typing import Any

import numpy as np

from wavesearch.synth.generators.base import (
    make_audio,
    validate_amplitude,
    validate_duration,
    validate_frequency,
)
from wavesearch.synth.models import SyntheticAudio

_NOTE_NAMES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_SCALE_INTERVALS: dict[str, tuple[int, ...]] = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "natural_minor": (0, 2, 3, 5, 7, 8, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "pentatonic_major": (0, 2, 4, 7, 9),
    "pentatonic_minor": (0, 3, 5, 7, 10),
    "chromatic": tuple(range(12)),
}
_CHORD_INTERVALS: dict[str, tuple[int, ...]] = {
    "major": (0, 4, 7),
    "minor": (0, 3, 7),
    "diminished": (0, 3, 6),
    "augmented": (0, 4, 8),
    "major_seventh": (0, 4, 7, 11),
    "minor_seventh": (0, 3, 7, 10),
    "dominant_seventh": (0, 4, 7, 10),
}
_INSTRUMENT_PROFILES: dict[str, dict[str, float]] = {
    "piano": {
        "partial_decay": 1.15,
        "time_decay": 2.3,
        "high_partial_decay": 0.16,
        "attack_seconds": 0.004,
        "release_seconds": 0.09,
        "vibrato_ratio": 0.0,
    },
    "guitar": {
        "partial_decay": 1.3,
        "time_decay": 1.5,
        "high_partial_decay": 0.1,
        "attack_seconds": 0.003,
        "release_seconds": 0.12,
        "vibrato_ratio": 0.0,
    },
    "flute": {
        "partial_decay": 2.5,
        "time_decay": 0.04,
        "high_partial_decay": 0.01,
        "attack_seconds": 0.045,
        "release_seconds": 0.06,
        "vibrato_ratio": 0.0015,
    },
    "violin": {
        "partial_decay": 0.85,
        "time_decay": 0.12,
        "high_partial_decay": 0.025,
        "attack_seconds": 0.08,
        "release_seconds": 0.07,
        "vibrato_ratio": 0.004,
    },
}
INSTRUMENT_PRESETS = tuple(_INSTRUMENT_PROFILES)


def note_to_frequency(
    note: int | float | str, tuning_reference_hz: float = 440.0
) -> float:
    """Convert a MIDI note number, frequency, or note name to hertz.

    Integer values and note names use MIDI numbering (C4 is MIDI 60). A float
    value is interpreted directly as a frequency in hertz.
    """
    if not np.isfinite(tuning_reference_hz) or tuning_reference_hz <= 0:
        raise ValueError("tuning_reference_hz must be finite and positive.")
    if isinstance(note, str):
        match = re.fullmatch(r"([A-Ga-g])([#b]?)(-?\d+)", note.strip())
        if match is None:
            raise ValueError(f"Invalid note name: {note!r}")
        letter, accidental, octave_text = match.groups()
        pitch_class = _NOTE_NAMES[letter.upper()]
        if accidental == "#":
            pitch_class += 1
        elif accidental == "b":
            pitch_class -= 1
        midi_number = (int(octave_text) + 1) * 12 + pitch_class
        return tuning_reference_hz * 2 ** ((midi_number - 69) / 12)
    if isinstance(note, bool) or not np.isfinite(note):
        raise ValueError("note must be a finite MIDI number, frequency, or name.")
    if isinstance(note, (int, np.integer)):
        return tuning_reference_hz * 2 ** ((int(note) - 69) / 12)
    if note <= 0:
        raise ValueError("A frequency note must be positive.")
    return float(note)


def _root_midi(root_note: int | str) -> int:
    if isinstance(root_note, (int, np.integer)) and not isinstance(root_note, bool):
        return int(root_note)
    if not isinstance(root_note, str):
        raise TypeError("root_note must be a MIDI integer or a note name.")
    match = re.fullmatch(r"([A-Ga-g])([#b]?)(-?\d+)", root_note.strip())
    if match is None:
        raise ValueError(f"Invalid note name: {root_note!r}")
    letter, accidental, octave_text = match.groups()
    pitch_class = _NOTE_NAMES[letter.upper()]
    pitch_class += 1 if accidental == "#" else -1 if accidental == "b" else 0
    return (int(octave_text) + 1) * 12 + pitch_class


def _envelope(
    frame_count: int, sample_rate: int, attack_seconds: float, release_seconds: float
) -> np.ndarray:
    if attack_seconds < 0 or release_seconds < 0:
        raise ValueError("Envelope durations cannot be negative.")
    envelope = np.ones(frame_count, dtype=np.float64)
    attack_frames = min(int(round(attack_seconds * sample_rate)), frame_count)
    release_frames = min(int(round(release_seconds * sample_rate)), frame_count)
    if attack_frames:
        envelope[:attack_frames] = np.linspace(
            0, 1, attack_frames, endpoint=False, dtype=np.float64
        )
    if release_frames:
        envelope[-release_frames:] = np.minimum(
            envelope[-release_frames:],
            np.linspace(1, 0, release_frames, endpoint=True, dtype=np.float64),
        )
    return envelope


def generate_note(
    note: int | float | str,
    duration_seconds: float,
    amplitude: float = 0.8,
    sample_rate: int = 44_100,
    tuning_reference_hz: float = 440.0,
    attack_seconds: float = 0.01,
    release_seconds: float = 0.03,
    channels: int = 1,
    seed: int | None = 0,
) -> SyntheticAudio:
    """Generate an enveloped sine note from a MIDI number, hertz, or note name."""
    frequency_hz = note_to_frequency(note, tuning_reference_hz)
    frame_count = validate_duration(duration_seconds, sample_rate)
    validate_frequency(frequency_hz, sample_rate)
    validate_amplitude(amplitude)
    envelope = _envelope(frame_count, sample_rate, attack_seconds, release_seconds)
    times = np.arange(frame_count, dtype=np.float64) / sample_rate
    samples = amplitude * envelope * np.sin(2 * np.pi * frequency_hz * times)
    return make_audio(
        samples,
        sample_rate=sample_rate,
        channels=channels,
        metadata={
            "generator": "musical_note",
            "parameters": {
                "note": note,
                "frequency_hz": frequency_hz,
                "duration_seconds": duration_seconds,
                "amplitude": amplitude,
                "sample_rate": sample_rate,
                "tuning_reference_hz": tuning_reference_hz,
                "attack_seconds": attack_seconds,
                "release_seconds": release_seconds,
                "channels": channels,
                "seed": seed,
            },
        },
    )


def generate_instrument_note(
    note: int | float | str,
    duration_seconds: float,
    instrument: str = "piano",
    amplitude: float = 0.8,
    sample_rate: int = 44_100,
    tuning_reference_hz: float = 440.0,
    channels: int = 1,
    seed: int | None = 0,
) -> SyntheticAudio:
    """Generate an instrument-like note from additive harmonics and envelopes.

    The presets are deterministic approximations, not physical instrument
    models or recordings. High partials above Nyquist are omitted.
    """
    instrument_key = instrument.lower().replace("-", "_").replace(" ", "_")
    if instrument_key not in _INSTRUMENT_PROFILES:
        supported = ", ".join(sorted(_INSTRUMENT_PROFILES))
        raise ValueError(
            f"Unsupported instrument {instrument!r}; choose from {supported}."
        )

    frequency_hz = note_to_frequency(note, tuning_reference_hz)
    frame_count = validate_duration(duration_seconds, sample_rate)
    validate_frequency(frequency_hz, sample_rate)
    validate_amplitude(amplitude)
    profile = _INSTRUMENT_PROFILES[instrument_key]
    partial_count = max(
        1,
        min(
            16,
            int(np.floor(np.nextafter(sample_rate / 2, 0) / frequency_hz)),
        ),
    )
    harmonics = np.arange(1, partial_count + 1, dtype=np.float64)
    partial_levels = harmonics ** (-profile["partial_decay"])
    partial_levels /= np.sum(partial_levels)

    times = np.arange(frame_count, dtype=np.float64) / sample_rate
    vibrato_hz = 5.2
    vibrato_phase = (
        2
        * np.pi
        * frequency_hz
        * profile["vibrato_ratio"]
        / vibrato_hz
        * (1 - np.cos(2 * np.pi * vibrato_hz * times))
    )
    base_phase = 2 * np.pi * frequency_hz * times + vibrato_phase
    envelope = _envelope(
        frame_count,
        sample_rate,
        profile["attack_seconds"],
        profile["release_seconds"],
    )
    samples = np.zeros(frame_count, dtype=np.float64)
    for harmonic, partial_level in zip(harmonics, partial_levels, strict=True):
        partial_decay = np.exp(
            -times
            * (profile["time_decay"] + profile["high_partial_decay"] * (harmonic - 1))
        )
        samples += partial_level * partial_decay * np.sin(harmonic * base_phase)
    samples *= amplitude * envelope

    return make_audio(
        samples,
        sample_rate=sample_rate,
        channels=channels,
        metadata={
            "generator": "instrument_note",
            "parameters": {
                "note": note,
                "frequency_hz": frequency_hz,
                "instrument": instrument_key,
                "duration_seconds": duration_seconds,
                "amplitude": amplitude,
                "sample_rate": sample_rate,
                "tuning_reference_hz": tuning_reference_hz,
                "channels": channels,
                "seed": seed,
            },
            "synthesis_model": "additive_instrument_preset_v1",
            "partials_used": partial_count,
            "instrument_profile": profile.copy(),
        },
    )


def _join_notes(
    notes: list[SyntheticAudio],
    *,
    sample_rate: int,
    channels: int,
    generator: str,
    parameters: dict[str, Any],
) -> SyntheticAudio:
    values = np.concatenate([note.samples for note in notes], axis=0)
    return SyntheticAudio(
        values,
        sample_rate,
        channels=channels,
        metadata={"generator": generator, "parameters": parameters},
    )


def generate_scale(
    root_note: int | str,
    scale_type: str = "major",
    octave_count: int = 1,
    note_duration_seconds: float = 0.25,
    amplitude: float = 0.7,
    sample_rate: int = 44_100,
    tuning_reference_hz: float = 440.0,
    channels: int = 1,
    seed: int | None = 0,
) -> SyntheticAudio:
    """Generate an ascending scale, including its final tonic octave."""
    scale_key = scale_type.lower().replace("-", "_").replace(" ", "_")
    if scale_key not in _SCALE_INTERVALS:
        raise ValueError(f"Unsupported scale type: {scale_type}")
    if isinstance(octave_count, bool) or octave_count < 1:
        raise ValueError("octave_count must be a positive integer.")
    if not isinstance(octave_count, int):
        raise TypeError("octave_count must be an integer.")
    root = _root_midi(root_note)
    intervals = _SCALE_INTERVALS[scale_key]
    midi_notes = [
        root + octave * 12 + interval
        for octave in range(octave_count)
        for interval in intervals
    ] + [root + octave_count * 12]
    notes = [
        generate_note(
            midi,
            note_duration_seconds,
            amplitude,
            sample_rate,
            tuning_reference_hz,
            channels=channels,
            seed=seed,
        )
        for midi in midi_notes
    ]
    return _join_notes(
        notes,
        sample_rate=sample_rate,
        channels=channels,
        generator="scale",
        parameters={
            "root_note": root_note,
            "scale_type": scale_key,
            "octave_count": octave_count,
            "note_duration_seconds": note_duration_seconds,
            "amplitude": amplitude,
            "sample_rate": sample_rate,
            "tuning_reference_hz": tuning_reference_hz,
            "seed": seed,
        },
    )


def generate_chord(
    root_note: int | str,
    chord_type: str = "major",
    duration_seconds: float = 1.0,
    amplitude: float = 0.7,
    sample_rate: int = 44_100,
    tuning_reference_hz: float = 440.0,
    attack_seconds: float = 0.01,
    release_seconds: float = 0.05,
    channels: int = 1,
    seed: int | None = 0,
) -> SyntheticAudio:
    """Generate a chord by summing simultaneous enveloped sine oscillators."""
    chord_key = chord_type.lower().replace("-", "_").replace(" ", "_")
    if chord_key not in _CHORD_INTERVALS:
        raise ValueError(f"Unsupported chord type: {chord_type}")
    frame_count = validate_duration(duration_seconds, sample_rate)
    validate_amplitude(amplitude)
    root = _root_midi(root_note)
    midi_notes = [root + interval for interval in _CHORD_INTERVALS[chord_key]]
    frequencies = [note_to_frequency(note, tuning_reference_hz) for note in midi_notes]
    for frequency in frequencies:
        validate_frequency(frequency, sample_rate)
    times = np.arange(frame_count, dtype=np.float64) / sample_rate
    envelope = _envelope(frame_count, sample_rate, attack_seconds, release_seconds)
    samples = sum(np.sin(2 * np.pi * frequency * times) for frequency in frequencies)
    samples = amplitude * envelope * samples / len(frequencies)
    return make_audio(
        samples,
        sample_rate=sample_rate,
        channels=channels,
        metadata={
            "generator": "chord",
            "parameters": {
                "root_note": root_note,
                "chord_type": chord_key,
                "midi_notes": midi_notes,
                "frequencies_hz": frequencies,
                "duration_seconds": duration_seconds,
                "amplitude": amplitude,
                "sample_rate": sample_rate,
                "tuning_reference_hz": tuning_reference_hz,
                "seed": seed,
            },
        },
    )


def generate_arpeggio(
    root_note: int | str,
    chord_type: str = "major",
    note_duration_seconds: float = 0.25,
    direction: str = "ascending",
    amplitude: float = 0.7,
    sample_rate: int = 44_100,
    tuning_reference_hz: float = 440.0,
    channels: int = 1,
    seed: int | None = 0,
) -> SyntheticAudio:
    """Play a chord's notes sequentially in ascending or descending order."""
    chord_key = chord_type.lower().replace("-", "_").replace(" ", "_")
    if chord_key not in _CHORD_INTERVALS:
        raise ValueError(f"Unsupported chord type: {chord_type}")
    if direction not in ("ascending", "descending"):
        raise ValueError("direction must be 'ascending' or 'descending'.")
    root = _root_midi(root_note)
    midi_notes = [root + interval for interval in _CHORD_INTERVALS[chord_key]]
    if direction == "descending":
        midi_notes.reverse()
    notes = [
        generate_note(
            midi,
            note_duration_seconds,
            amplitude,
            sample_rate,
            tuning_reference_hz,
            channels=channels,
            seed=seed,
        )
        for midi in midi_notes
    ]
    return _join_notes(
        notes,
        sample_rate=sample_rate,
        channels=channels,
        generator="arpeggio",
        parameters={
            "root_note": root_note,
            "chord_type": chord_key,
            "midi_notes": midi_notes,
            "direction": direction,
            "note_duration_seconds": note_duration_seconds,
            "sample_rate": sample_rate,
            "seed": seed,
        },
    )


def generate_harmonic_tone(
    fundamental_frequency_hz: float,
    duration_seconds: float,
    harmonic_amplitudes: dict[int, float] | None = None,
    harmonic_decay: float = 1.0,
    amplitude: float = 0.8,
    sample_rate: int = 44_100,
    channels: int = 1,
    seed: int | None = 0,
) -> SyntheticAudio:
    """Generate a tone from a fundamental and its configured harmonics."""
    frame_count = validate_duration(duration_seconds, sample_rate)
    validate_frequency(fundamental_frequency_hz, sample_rate)
    validate_amplitude(amplitude)
    if harmonic_decay < 0 or not np.isfinite(harmonic_decay):
        raise ValueError("harmonic_decay must be finite and non-negative.")
    if harmonic_amplitudes is None:
        harmonic_amplitudes = {
            harmonic: 1 / harmonic**harmonic_decay for harmonic in range(1, 9)
        }
    if not harmonic_amplitudes or any(
        isinstance(harmonic, bool)
        or not isinstance(harmonic, int)
        or harmonic < 1
        or not np.isfinite(level)
        or level < 0
        for harmonic, level in harmonic_amplitudes.items()
    ):
        raise ValueError(
            "Harmonics must be positive integers with non-negative levels."
        )
    for harmonic in harmonic_amplitudes:
        if fundamental_frequency_hz * harmonic >= sample_rate / 2:
            raise ValueError("All harmonic frequencies must remain below Nyquist.")

    times = np.arange(frame_count, dtype=np.float64) / sample_rate
    divisor = sum(harmonic_amplitudes.values())
    samples = np.zeros(frame_count, dtype=np.float64)
    for harmonic, level in harmonic_amplitudes.items():
        samples += level * np.sin(
            2 * np.pi * fundamental_frequency_hz * harmonic * times
        )
    samples = amplitude * samples / max(divisor, 1.0)
    return make_audio(
        samples,
        sample_rate=sample_rate,
        channels=channels,
        metadata={
            "generator": "harmonic_tone",
            "parameters": {
                "fundamental_frequency_hz": fundamental_frequency_hz,
                "duration_seconds": duration_seconds,
                "harmonic_amplitudes": harmonic_amplitudes,
                "harmonic_decay": harmonic_decay,
                "amplitude": amplitude,
                "sample_rate": sample_rate,
                "seed": seed,
            },
        },
    )
