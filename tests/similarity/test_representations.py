import numpy as np
import pytest

from wavesearch.similarity import (
    AudioRepresentation,
    InMemoryDataset,
    SimilarityResult,
    compute_cwt,
    compute_dwt,
    compute_features,
    compute_frequency_band_energy,
    compute_stft,
    create_representation,
)
from wavesearch.synth import generate_sine


def test_representation_calculations_are_lazy_and_cache_wavelet_data() -> None:
    audio = generate_sine(440, 1, sample_rate=8_000)
    representation = create_representation(audio, name="A4")

    assert representation.dwt_coefficients is None
    assert representation.stft_magnitude is None
    assert representation.cwt_coefficients is None

    coefficients = compute_dwt(representation, level=4)
    stft = compute_stft(representation, nperseg=512, hop_length=128)
    cwt = compute_cwt(representation, scales=np.arange(1, 9))
    bands = compute_frequency_band_energy(representation)
    features = compute_features(representation)

    assert coefficients is representation.dwt_coefficients
    assert len(coefficients) == 5
    assert stft[2].shape == (257, 59)
    assert representation.stft_magnitude is compute_stft(representation)[2]
    assert cwt[0].shape == (8, audio.samples.shape[0])
    assert cwt[1].shape == (8,)
    assert np.isclose(np.sum(bands), 1)
    assert np.isfinite(list(features.values())).all()
    assert features["dominant_frequency_hz"] == pytest.approx(440, abs=2)


def test_audio_adapter_downmixes_stereo_and_validates_input() -> None:
    stereo = AudioRepresentation(
        name="stereo",
        samples=np.array([[0.5, -0.5], [0.25, 0.25]]),
        sample_rate=8_000,
    )

    assert stereo.samples.shape == (2,)
    np.testing.assert_allclose(stereo.samples, [0.0, 0.25])
    assert stereo.duration == pytest.approx(2 / 8_000)

    with pytest.raises(ValueError, match="finite"):
        AudioRepresentation("invalid", np.array([np.nan]), 8_000)


def test_in_memory_dataset_adds_and_retrieves_audio_without_persistence() -> None:
    dataset = InMemoryDataset()
    added = dataset.add_signal(generate_sine(220, 0.2, sample_rate=8_000), name="A3")

    assert dataset.get_signal("A3").name == "A3"
    assert dataset.get_representation("A3") is added
    assert len(dataset.signals) == 1
    assert len(dataset.representations) == 1


def test_similarity_result_enforces_the_shared_score_convention() -> None:
    result = SimilarityResult(
        "first",
        "second",
        0.75,
        {"waveform": 0.8},
        "exact",
    )

    assert result.score == 0.75
    with pytest.raises(ValueError, match="between 0 and 1"):
        SimilarityResult("first", "second", 1.1, {}, "exact")
