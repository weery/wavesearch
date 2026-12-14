"""Small named dataset presets."""

from wavesearch.synth.datasets.builder import DatasetBuilder, SyntheticDataset


def basic_signals_v1(
    count: int = 100, seed: int | None = 0, sample_rate: int = 44_100
) -> SyntheticDataset:
    """Build the first reproducible basic-signal dataset preset."""
    return (
        DatasetBuilder(
            seed=seed,
            sample_rate=sample_rate,
            dataset_id="basic_signals_v1",
        )
        .add_basic_signals(count)
        .build()
    )
