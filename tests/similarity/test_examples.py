from wavesearch.similarity import build_example_dataset


def test_example_dataset_contains_the_ten_documented_relationships() -> None:
    dataset = build_example_dataset(sample_rate=8_000)

    assert len(dataset) == 10
    assert {
        "sine_440",
        "sine_440_quieter",
        "sine_440_noisy",
        "piano_a4",
        "guitar_a4",
        "piano_a5",
        "piano_c_major_melody",
        "c_major_melody_transposed",
        "c_major_melody_slow",
        "different_melody",
    } == {signal.name for signal in dataset.signals}
    assert all(signal.metadata.get("known_relationship") for signal in dataset.signals)
