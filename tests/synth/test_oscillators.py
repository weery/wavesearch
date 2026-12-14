import numpy as np
import pytest

from wavesearch.synth import (
    SyntheticAudio,
    generate_sawtooth,
    generate_sine,
    generate_square,
    generate_triangle,
)


@pytest.mark.parametrize(
    "generator",
    [generate_sine, generate_square, generate_triangle, generate_sawtooth],
)
def test_oscillators_have_expected_shape_and_periodicity(generator) -> None:
    audio = generator(200, 1, amplitude=0.6, sample_rate=8_000)

    assert isinstance(audio, SyntheticAudio)
    assert audio.samples.shape == (8_000, 1)
    assert audio.samples.dtype in (np.float32, np.float64)
    assert np.isfinite(audio.samples).all()
    assert audio.peak_amplitude <= 0.6 + 1e-6
    periodic_matches = np.abs(audio.samples[:-40] - audio.samples[40:]) <= 2e-5
    assert np.mean(periodic_matches) > 0.98


def test_sine_frequency_and_stereo_shape() -> None:
    audio = generate_sine(440, 1, sample_rate=8_000, channels=2)
    spectrum = np.abs(np.fft.rfft(audio.samples[:, 0]))

    assert audio.channels == 2
    assert audio.samples.shape == (8_000, 2)
    assert np.argmax(spectrum) == 440
    np.testing.assert_array_equal(audio.samples[:, 0], audio.samples[:, 1])


def test_square_duty_cycle_and_nyquist_are_validated() -> None:
    with pytest.raises(ValueError, match="duty_cycle"):
        generate_square(440, 1, duty_cycle=1, sample_rate=8_000)
    with pytest.raises(ValueError, match="Nyquist"):
        generate_sine(4_000, 1, sample_rate=8_000)
