import numpy as np
import pytest

from wavesearch.synth import (
    generate_arpeggio,
    generate_chord,
    generate_harmonic_tone,
    generate_instrument_note,
    generate_note,
    generate_scale,
    note_to_frequency,
)


def test_note_names_and_midi_numbers_use_reference_tuning() -> None:
    assert note_to_frequency("A4") == pytest.approx(440)
    assert note_to_frequency(69) == pytest.approx(440)
    assert note_to_frequency("C4") == pytest.approx(261.625565, rel=1e-6)
    assert note_to_frequency(442.0) == 442.0


def test_scale_chord_and_arpeggio_lengths_and_metadata() -> None:
    scale = generate_scale("C4", "major", note_duration_seconds=0.1, sample_rate=8_000)
    chord = generate_chord("C4", "major", duration_seconds=1, sample_rate=8_000)
    arpeggio = generate_arpeggio(
        "C4", "major", note_duration_seconds=0.1, sample_rate=8_000
    )

    assert scale.samples.shape[0] == 8 * 800
    assert chord.samples.shape == (8_000, 1)
    assert arpeggio.samples.shape[0] == 3 * 800
    assert chord.metadata["parameters"]["frequencies_hz"] == pytest.approx(
        [note_to_frequency(note) for note in (60, 64, 67)]
    )


def test_harmonic_tone_has_expected_partial_bins_and_rejects_aliasing() -> None:
    audio = generate_harmonic_tone(
        500,
        1,
        {1: 1, 2: 0.5},
        amplitude=0.8,
        sample_rate=8_000,
    )
    peaks = np.argsort(np.abs(np.fft.rfft(audio.samples[:, 0])))[-3:]

    assert 500 in peaks
    assert 1_000 in peaks
    with pytest.raises(ValueError, match="Nyquist"):
        generate_harmonic_tone(2_000, 1, {2: 1}, sample_rate=8_000)


def test_note_envelope_reduces_boundary_discontinuity() -> None:
    note = generate_note("A4", 0.1, sample_rate=8_000)

    assert note.samples[0, 0] == pytest.approx(0)
    assert abs(note.samples[-1, 0]) < 0.01


def test_instrument_presets_are_distinct_deterministic_and_bounded() -> None:
    piano = generate_instrument_note("A4", 0.5, "piano", sample_rate=8_000)
    repeat = generate_instrument_note("A4", 0.5, "piano", sample_rate=8_000)
    flute = generate_instrument_note("A4", 0.5, "flute", sample_rate=8_000)

    np.testing.assert_array_equal(piano.samples, repeat.samples)
    assert not np.array_equal(piano.samples, flute.samples)
    assert piano.metadata["parameters"]["instrument"] == "piano"
    assert piano.metadata["generator"] == "instrument_note"
    assert np.isfinite(piano.samples).all()
    assert np.max(np.abs(piano.samples)) <= 0.8


def test_instrument_note_limits_partials_and_rejects_unknown_presets() -> None:
    high_note = generate_instrument_note(3_900.0, 0.1, sample_rate=8_000)

    assert high_note.metadata["partials_used"] == 1
    with pytest.raises(ValueError, match="Unsupported instrument"):
        generate_instrument_note("A4", 0.1, "saxophone", sample_rate=8_000)
