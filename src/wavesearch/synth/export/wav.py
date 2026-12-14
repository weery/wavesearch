"""WAV export and re-import using SoundFile."""

from pathlib import Path

import numpy as np
import soundfile as sf

from wavesearch.synth.models import SyntheticAudio
from wavesearch.synth.validation import check_finite

_SUPPORTED_SUBTYPES = {"PCM_16", "PCM_24", "FLOAT"}


def save_wav(
    audio: SyntheticAudio,
    path: str | Path,
    subtype: str = "PCM_16",
    *,
    create_parents: bool = True,
) -> Path:
    """Write WAV audio; reject invalid samples and PCM clipping rather than clip."""
    if subtype not in _SUPPORTED_SUBTYPES:
        raise ValueError(f"Unsupported WAV subtype: {subtype}")
    check_finite(audio)
    if subtype.startswith("PCM_") and audio.peak_amplitude > 1:
        raise ValueError(
            "PCM WAV export would clip samples outside [-1, 1]; normalize explicitly."
        )
    target = Path(path)
    if target.suffix.lower() != ".wav":
        raise ValueError("WAV output path must use the .wav extension.")
    if create_parents:
        target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        target,
        audio.samples,
        audio.sample_rate,
        format="WAV",
        subtype=subtype,
    )
    return target


def read_wav(path: str | Path) -> SyntheticAudio:
    """Read a WAV file into the shared float audio representation."""
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    return SyntheticAudio(
        np.asarray(samples, dtype=np.float32),
        int(sample_rate),
        metadata={"source": str(path), "generator": "wav_import"},
    )
