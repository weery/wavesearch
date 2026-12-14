import numpy as np
import pytest

from wavesearch.synth import (
    generate_exponential_sweep,
    generate_linear_sweep,
    generate_logarithmic_sweep,
)


@pytest.mark.parametrize(
    "generator",
    [generate_linear_sweep, generate_logarithmic_sweep, generate_exponential_sweep],
)
def test_sweep_duration_and_frequency_endpoints(generator) -> None:
    audio = generator(100, 1_000, 2, sample_rate=8_000)

    assert audio.samples.shape == (16_000, 1)
    assert audio.metadata["frequency_trajectory_hz"] == [100.0, 1_000.0]
    assert audio.peak_amplitude <= 0.8 + 1e-6


def test_linear_sweep_has_a_changing_phase_increment() -> None:
    audio = generate_linear_sweep(100, 3_000, 2, sample_rate=8_192)
    first_half = np.abs(np.fft.rfft(audio.samples[:8_192, 0]))
    second_half = np.abs(np.fft.rfft(audio.samples[8_192:, 0]))
    frequencies = np.fft.rfftfreq(8_192, 1 / 8_192)

    assert frequencies[np.argmax(second_half)] > frequencies[np.argmax(first_half)]


def test_sweep_rejects_frequency_at_nyquist() -> None:
    with pytest.raises(ValueError, match="Nyquist"):
        generate_linear_sweep(100, 4_000, 1, sample_rate=8_000)
