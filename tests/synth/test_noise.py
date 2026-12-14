from typing import Literal

import numpy as np
import pytest
from scipy import signal

from wavesearch.synth import generate_noise, generate_pink_noise, generate_white_noise


def test_noise_is_seeded_and_supports_requested_rms() -> None:
    first = generate_white_noise(2, rms=0.2, sample_rate=8_000, seed=4)
    same = generate_white_noise(2, rms=0.2, sample_rate=8_000, seed=4)
    different = generate_white_noise(2, rms=0.2, sample_rate=8_000, seed=5)

    np.testing.assert_array_equal(first.samples, same.samples)
    assert not np.array_equal(first.samples, different.samples)
    assert first.rms == pytest.approx(0.2, abs=1e-6)
    assert first.peak_amplitude <= 1


@pytest.mark.parametrize(
    ("kind", "expected_slope"),
    [("white", 0), ("pink", -1), ("brown", -2)],
)
def test_noise_has_documented_approximate_spectral_slope(
    kind: Literal["white", "pink", "brown"], expected_slope: int
) -> None:
    audio = generate_noise(kind, 4, rms=0.1, sample_rate=8_192, seed=10)
    frequencies, power = signal.welch(audio.samples[:, 0], fs=8_192, nperseg=4_096)
    selected = (frequencies >= 20) & (frequencies <= 1_000)
    slope = np.polyfit(np.log10(frequencies[selected]), np.log10(power[selected]), 1)[0]

    assert slope == pytest.approx(expected_slope, abs=0.35)
    assert np.isfinite(audio.samples).all()


def test_pink_noise_records_approximation_metadata() -> None:
    audio = generate_pink_noise(0.5, seed=7)

    assert "approximately 1/f power" in audio.metadata["spectral_approximation"]
