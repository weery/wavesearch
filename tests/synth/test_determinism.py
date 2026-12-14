import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from wavesearch.synth import generate_noise, generate_sine


def test_seeded_generators_reproduce_samples_and_ids() -> None:
    first = generate_noise("pink", 1, seed=99)
    second = generate_noise("pink", 1, seed=99)
    another_seed = generate_noise("pink", 1, seed=100)

    np.testing.assert_array_equal(first.samples, second.samples)
    assert first.signal_id == second.signal_id
    assert not np.array_equal(first.samples, another_seed.samples)


@settings(max_examples=20, deadline=None)
@given(
    frequency=st.floats(
        min_value=10, max_value=3_900, allow_nan=False, allow_infinity=False
    ),
    amplitude=st.floats(
        min_value=0, max_value=1, allow_nan=False, allow_infinity=False
    ),
    duration=st.floats(
        min_value=0.01, max_value=0.5, allow_nan=False, allow_infinity=False
    ),
)
def test_generated_sine_properties(
    frequency: float, amplitude: float, duration: float
) -> None:
    audio = generate_sine(frequency, duration, amplitude, sample_rate=8_000, seed=5)

    assert np.isfinite(audio.samples).all()
    assert audio.peak_amplitude <= amplitude + 1e-6
    assert audio.samples.shape[0] == round(duration * 8_000)
