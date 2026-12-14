import json

import numpy as np
import pytest

from wavesearch.synth import (
    SyntheticAudio,
    generate_sine,
    load_manifest,
    read_wav,
    save_manifest,
    save_wav,
)


@pytest.mark.parametrize("subtype", ["PCM_16", "PCM_24", "FLOAT"])
def test_wav_export_and_reimport_preserve_format_and_duration(
    subtype: str, tmp_path
) -> None:
    source = generate_sine(440, 0.5, sample_rate=8_000)
    path = save_wav(source, tmp_path / f"tone-{subtype}.wav", subtype)
    restored = read_wav(path)

    assert restored.sample_rate == source.sample_rate
    assert restored.channels == source.channels
    assert restored.duration_seconds == pytest.approx(source.duration_seconds)
    assert np.isfinite(restored.samples).all()


def test_pcm_export_rejects_clipping_and_manifest_round_trips(tmp_path) -> None:
    clipped = SyntheticAudio(np.array([[1.1]], dtype=np.float32), 8_000)
    with pytest.raises(ValueError, match="clip"):
        save_wav(clipped, tmp_path / "clipped.wav")

    manifest_path = save_manifest(
        {"schema_version": 1, "signals": []}, tmp_path / "m.json"
    )
    assert load_manifest(manifest_path) == {"schema_version": 1, "signals": []}
    assert json.loads(manifest_path.read_text())["schema_version"] == 1
