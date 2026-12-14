import numpy as np

from wavesearch.synth import (
    evaluate_wavelet_collision_candidate,
    generate_harmonic_similarity_pair,
    generate_localized_difference_pair,
    generate_phase_variation_pair,
    generate_temporal_structure_pair,
    generate_wavelet_collision_candidates,
)


def test_adversarial_pairs_record_expected_relationships() -> None:
    pairs = [
        generate_temporal_structure_pair(sample_rate=8_000),
        generate_localized_difference_pair(sample_rate=8_000),
        generate_phase_variation_pair(sample_rate=8_000),
        generate_harmonic_similarity_pair(sample_rate=8_000),
    ]

    for pair in pairs:
        assert pair.signal_a.signal_id != pair.signal_b.signal_id
        assert pair.expected_similarities
        assert pair.expected_differences
        assert pair.to_manifest()["signal_ids"] == [
            pair.signal_a.signal_id,
            pair.signal_b.signal_id,
        ]


def test_phase_variation_preserves_magnitude_spectrum() -> None:
    pair = generate_phase_variation_pair(sample_rate=8_000)
    spectrum_a = np.abs(np.fft.rfft(pair.signal_a.samples[:, 0]))
    spectrum_b = np.abs(np.fft.rfft(pair.signal_b.samples[:, 0]))

    np.testing.assert_allclose(spectrum_a, spectrum_b, atol=1e-8)


def test_wavelet_candidates_are_evaluated_not_guaranteed() -> None:
    pair = generate_wavelet_collision_candidates(
        count=1, duration_seconds=0.5, sample_rate=8_000
    )[0]
    result = evaluate_wavelet_collision_candidate(
        pair,
        lambda audio: np.array([audio.rms]),
        tolerance=1,
    )

    assert result["feature_distance"] >= 0
    assert result["within_tolerance"] is True
