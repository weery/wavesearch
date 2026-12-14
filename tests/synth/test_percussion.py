import numpy as np

from wavesearch.synth import (
    generate_hihat,
    generate_kick,
    generate_rhythm,
    generate_snare,
)


def test_percussion_is_finite_seeded_and_bounded() -> None:
    for generator in (generate_kick, generate_snare, generate_hihat):
        first = generator(sample_rate=8_000, seed=17)
        same = generator(sample_rate=8_000, seed=17)

        np.testing.assert_array_equal(first.samples, same.samples)
        assert np.isfinite(first.samples).all()
        assert first.peak_amplitude <= 1


def test_rhythm_event_timing_matches_tempo_and_time_signature() -> None:
    rhythm = generate_rhythm(
        bpm=120,
        time_signature=(4, 4),
        bars=2,
        sample_rate=8_000,
        seed=3,
    )

    assert rhythm.duration_seconds == 4
    assert rhythm.metadata["events"][0]["onset_seconds"] == 0
    assert any(event["onset_seconds"] == 0.5 for event in rhythm.metadata["events"])
    assert [event["onset_seconds"] for event in rhythm.metadata["events"]] == sorted(
        event["onset_seconds"] for event in rhythm.metadata["events"]
    )
