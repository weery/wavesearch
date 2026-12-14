"""Reusable checks for generated audio."""

import numpy as np

from wavesearch.synth.models import SyntheticAudio


def check_finite(audio: SyntheticAudio) -> None:
    """Raise if an audio signal contains NaN or infinite samples."""
    if not np.isfinite(audio.samples).all():
        raise ValueError("Audio contains non-finite samples.")


def check_clipping(audio: SyntheticAudio, *, limit: float = 1.0) -> None:
    """Raise if any sample exceeds the requested absolute amplitude limit."""
    if limit <= 0:
        raise ValueError("limit must be positive.")
    if audio.peak_amplitude > limit:
        raise ValueError(
            f"Peak amplitude {audio.peak_amplitude:.6g} exceeds limit {limit:.6g}."
        )


def check_signal(audio: SyntheticAudio, *, max_amplitude: float | None = 1.0) -> None:
    """Validate the audio representation and optionally enforce a peak limit."""
    check_finite(audio)
    if max_amplitude is not None:
        check_clipping(audio, limit=max_amplitude)
