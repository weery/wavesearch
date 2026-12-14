"""Small wall-clock benchmarks for the documented synthesis workloads."""

import tempfile
from pathlib import Path
from time import perf_counter
from typing import Callable

from wavesearch.synth import generate_sine
from wavesearch.synth.datasets import DatasetBuilder


def measure(label: str, action: Callable[[], object]) -> None:
    start = perf_counter()
    action()
    print(f"{label}: {perf_counter() - start:.3f}s")


def main() -> None:
    measure(
        "Generate one 5-second sine",
        lambda: generate_sine(440, 5, seed=42),
    )
    for count in (100, 1_000):
        measure(
            f"Generate {count} short signals",
            lambda count=count: (
                DatasetBuilder(
                    seed=42,
                    duration_range=(0.1, 0.2),
                )
                .add_basic_signals(count)
                .build()
            ),
        )
    with tempfile.TemporaryDirectory(prefix="wavesynth-benchmark-") as directory:
        measure(
            "Generate and export a complete synthetic dataset",
            lambda: (
                DatasetBuilder(seed=42, dataset_id="benchmark")
                .add_basic_signals(100)
                .add_musical_signals(100)
                .add_percussion_signals(50)
                .add_adversarial_pairs(20)
                .build()
                .export(Path(directory) / "dataset")
            ),
        )


if __name__ == "__main__":
    main()
