import numpy as np
import pytest

from wavesearch.similarity import (
    compare_all,
    compare_exact,
    compare_musical,
    compare_structural,
)
from wavesearch.similarity.examples import build_example_dataset
from wavesearch.synth import (
    SyntheticAudio,
    generate_instrument_note,
    generate_sine,
    resample_audio,
)


def test_exact_similarity_ranks_same_signal_variants_above_other_tones() -> None:
    original = generate_sine(440, 1, sample_rate=8_000)
    quieter = SyntheticAudio(original.samples * 0.2, 8_000)
    resampled = resample_audio(original, 16_000)
    unrelated = generate_sine(660, 1, sample_rate=8_000)

    identical_score = compare_exact(original, original).score
    quieter_score = compare_exact(original, quieter).score
    resampled_score = compare_exact(original, resampled).score
    unrelated_score = compare_exact(original, unrelated).score

    assert identical_score > unrelated_score
    assert quieter_score > unrelated_score
    assert resampled_score > unrelated_score


def test_exact_similarity_prefers_a_noisy_copy_over_an_unrelated_signal() -> None:
    original = generate_sine(440, 1, sample_rate=8_000)
    rng = np.random.default_rng(42)
    noisy = SyntheticAudio(
        original.samples + rng.normal(0, 0.02, original.samples.shape),
        8_000,
    )
    unrelated = generate_sine(1_200, 1, sample_rate=8_000)

    assert (
        compare_exact(original, noisy).score > compare_exact(original, unrelated).score
    )


def test_exact_similarity_aligns_a_small_timing_offset() -> None:
    original = generate_sine(440, 1, sample_rate=8_000)
    delayed_samples = np.pad(original.samples[:, 0], (32, 0))[:-32]
    delayed = SyntheticAudio(delayed_samples, 8_000)
    unrelated = generate_sine(660, 1, sample_rate=8_000)

    assert (
        compare_exact(original, delayed).score
        > compare_exact(original, unrelated).score
    )


def test_structural_similarity_uses_temporal_energy_distribution() -> None:
    tone = generate_sine(440, 0.25, sample_rate=8_000).samples[:, 0]
    first = np.zeros(8_000)
    second = np.zeros(8_000)
    first[: tone.size] = tone
    second[-tone.size :] = tone
    first_audio = SyntheticAudio(first, 8_000)
    delayed_audio = SyntheticAudio(second, 8_000)
    louder_audio = SyntheticAudio(first * 0.25, 8_000)

    delayed_score = compare_structural(first_audio, delayed_audio).score
    louder_score = compare_structural(first_audio, louder_audio).score

    assert louder_score > delayed_score


def test_musical_similarity_captures_instrument_transposition_octave_and_tempo() -> (
    None
):
    dataset = build_example_dataset(sample_rate=8_000)
    piano = dataset.get_representation("piano_c_major_melody")
    notes = (60, 62, 64, 67, 64, 62, 60)
    guitar_samples = np.concatenate(
        [
            generate_instrument_note(
                note, 0.16, "guitar", sample_rate=8_000, seed=0
            ).samples[:, 0]
            for note in notes
        ]
    )
    guitar = SyntheticAudio(
        guitar_samples,
        8_000,
        metadata={
            "melody": {
                "midi_notes": list(notes),
                "onsets_seconds": [index * 0.16 for index in range(len(notes))],
                "durations_seconds": [0.16] * len(notes),
            }
        },
    )
    transposed = dataset.get_representation("c_major_melody_transposed")
    slower = dataset.get_representation("c_major_melody_slow")
    different = dataset.get_representation("different_melody")

    different_instrument_content = compare_musical(piano, guitar).score
    transposed_content = compare_musical(piano, transposed).score
    slower_content = compare_musical(piano, slower).score
    different_content = compare_musical(piano, different).score

    assert different_instrument_content > different_content
    assert transposed_content > different_content
    assert slower_content > different_content

    octave_pair = compare_musical(
        dataset.get_representation("piano_a4"),
        dataset.get_representation("piano_a5"),
        octave_invariant=True,
    ).score
    register_sensitive = compare_musical(
        dataset.get_representation("piano_a4"),
        dataset.get_representation("piano_a5"),
        octave_invariant=False,
    ).score
    assert octave_pair >= register_sensitive


def test_compare_all_returns_all_modes_with_component_scores() -> None:
    signal_a = generate_sine(440, 0.5, sample_rate=8_000)
    signal_b = generate_sine(442, 0.5, sample_rate=8_000)

    results = compare_all(signal_a, signal_b)

    assert set(results) == {"exact", "structural", "musical"}
    assert all(0 <= result.score <= 1 for result in results.values())
    assert all(result.component_scores for result in results.values())


def test_musical_similarity_rejects_empty_weight_configuration() -> None:
    audio = generate_sine(440, 0.5, sample_rate=8_000)

    with pytest.raises(ValueError, match="weights"):
        compare_musical(audio, audio, weights={})
