"""Build a reproducible dataset spanning core generator categories."""

from wavesearch.synth.datasets import DatasetBuilder


def main() -> None:
    dataset = (
        DatasetBuilder(seed=42, dataset_id="basic_signals_v1")
        .add_basic_signals(count=30)
        .add_musical_signals(count=20)
        .add_percussion_signals(count=10)
        .add_adversarial_pairs(count=4)
        .build()
    )
    print(dataset.export("datasets"))


if __name__ == "__main__":
    main()
