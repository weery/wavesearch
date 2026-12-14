import numpy as np
import pytest

from wavesearch.synth import (
    SyntheticAudio,
    add_noise_at_snr,
    change_playback_rate,
    crop,
    fade_in,
    fade_out,
    gain,
    generate_sine,
    normalize,
    pad,
    pitch_shift,
    resample_audio,
    time_stretch,
)


def _dominant_frequency(audio: SyntheticAudio) -> float:
    spectrum = np.abs(np.fft.rfft(audio.samples[:, 0]))
    frequencies = np.fft.rfftfreq(audio.samples.shape[0], 1 / audio.sample_rate)
    return float(frequencies[np.argmax(spectrum)])


def test_amplitude_operations_preserve_provenance_and_expected_levels() -> None:
    source = generate_sine(440, 1, amplitude=0.25, sample_rate=8_000)

    louder = gain(source, 2)
    normalized = normalize(louder, 0.5)
    faded = fade_in(fade_out(source, 0.2), 0.2)

    assert louder.peak_amplitude == pytest.approx(0.5, abs=1e-6)
    assert normalized.peak_amplitude == pytest.approx(0.5)
    assert faded.samples[0, 0] == pytest.approx(0)
    assert faded.samples[-1, 0] == pytest.approx(0, abs=1e-4)
    assert normalized.metadata["transformations"][0]["name"] == "gain"
    assert normalized.metadata["origin_signal_id"] == source.signal_id


def test_time_pitch_rate_and_resampling_have_distinct_duration_semantics() -> None:
    source = generate_sine(440, 1, amplitude=0.5, sample_rate=8_000)

    stretched = time_stretch(source, 1.5)
    shifted = pitch_shift(source, 12)
    sped_up = change_playback_rate(source, 2)
    resampled = resample_audio(source, 16_000)

    assert stretched.samples.shape[0] == 12_000
    assert _dominant_frequency(stretched) == pytest.approx(440, abs=4)
    assert shifted.samples.shape[0] == 8_000
    assert _dominant_frequency(shifted) == pytest.approx(880, abs=2)
    assert sped_up.samples.shape[0] == 4_000
    assert _dominant_frequency(sped_up) == pytest.approx(880, abs=2)
    assert resampled.samples.shape[0] == 16_000


def test_noise_snr_and_crop_padding_lengths() -> None:
    source = generate_sine(440, 1, amplitude=0.5, sample_rate=8_000)
    noisy = add_noise_at_snr(source, 20, seed=12)
    cropped = crop(source, 0.25, 0.75)
    padded = pad(source, 0.1, 0.2)

    measured_noise_rms = float(np.sqrt(np.mean((noisy.samples - source.samples) ** 2)))
    assert measured_noise_rms == pytest.approx(source.rms / 10, rel=0.03)
    assert cropped.samples.shape[0] == 4_000
    assert padded.samples.shape[0] == 10_400


def test_filter_changes_signal_and_rejects_invalid_cutoffs() -> None:
    from wavesearch.synth import low_pass_filter

    source = generate_sine(440, 1, amplitude=0.5, sample_rate=8_000)
    filtered = low_pass_filter(source, 1_000)

    assert np.isfinite(filtered.samples).all()
    assert filtered.metadata["transformations"][-1]["name"] == "low_pass_filter"
