"""In-memory exact, structural, and musical similarity experiments."""

from wavesearch.similarity.examples import (
    build_example_dataset,
    compare_dataset,
    format_comparison_report,
)
from wavesearch.similarity.models import (
    AudioInput,
    AudioRepresentation,
    InMemoryDataset,
    SimilarityResult,
    WaveRepresentation,
)
from wavesearch.similarity.representations import (
    compute_cwt,
    compute_dwt,
    compute_dwt_energy,
    compute_features,
    compute_frequency_band_energy,
    compute_stft,
    create_representation,
    to_audio_representation,
)
from wavesearch.similarity.similarity import (
    compare_all,
    compare_exact,
    compare_musical,
    compare_structural,
)

__all__ = [
    "AudioInput",
    "AudioRepresentation",
    "InMemoryDataset",
    "SimilarityResult",
    "WaveRepresentation",
    "build_example_dataset",
    "compare_all",
    "compare_dataset",
    "compare_exact",
    "compare_musical",
    "compare_structural",
    "compute_cwt",
    "compute_dwt",
    "compute_dwt_energy",
    "compute_features",
    "compute_frequency_band_energy",
    "compute_stft",
    "create_representation",
    "format_comparison_report",
    "to_audio_representation",
]
