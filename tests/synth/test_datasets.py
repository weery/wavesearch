import json

import numpy as np

from wavesearch.synth.datasets import DatasetBuilder
from wavesearch.synth.export import load_manifest


def test_dataset_generation_is_reproducible() -> None:
    first = DatasetBuilder(seed=42, sample_rate=8_000).add_basic_signals(9).build()
    second = DatasetBuilder(seed=42, sample_rate=8_000).add_basic_signals(9).build()

    assert first.to_manifest() == second.to_manifest()
    for signal_a, signal_b in zip(first.signals, second.signals, strict=True):
        np.testing.assert_array_equal(signal_a.samples, signal_b.samples)


def test_dataset_export_separates_audio_and_manifest(tmp_path) -> None:
    dataset = (
        DatasetBuilder(seed=7, sample_rate=8_000, dataset_id="tiny")
        .add_basic_signals(2)
        .add_adversarial_pairs(1)
        .build()
    )
    manifest_path = dataset.export(tmp_path)
    manifest = load_manifest(manifest_path)

    assert manifest["schema_version"] == 1
    assert len(manifest["signals"]) == 4
    assert manifest_path.parent.name == "manifests"
    assert all(
        (manifest_path.parent / signal["filename"]).exists()
        for signal in manifest["signals"]
    )
    assert len(manifest["relationships"]) == 1
    json.dumps(manifest)


def test_musical_dataset_manifest_records_instrument_presets(tmp_path) -> None:
    dataset = (
        DatasetBuilder(seed=17, sample_rate=8_000, dataset_id="musical")
        .add_musical_signals(3)
        .build()
    )
    manifest = load_manifest(dataset.export(tmp_path))

    instrument_signals = [
        signal
        for signal in manifest["signals"]
        if signal["generator"] == "instrument_note"
    ]
    assert len(instrument_signals) == 1
    assert instrument_signals[0]["parameters"]["instrument"] in {
        "piano",
        "guitar",
        "flute",
        "violin",
    }
