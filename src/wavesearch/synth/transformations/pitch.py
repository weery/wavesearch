"""Pitch transformations distinct from playback-rate changes."""

from fractions import Fraction

import numpy as np
from scipy import signal

from wavesearch.synth.models import SyntheticAudio
from wavesearch.synth.transformations.base import transformed_audio
from wavesearch.synth.transformations.time import time_stretch


def pitch_shift(audio: SyntheticAudio, semitones: float) -> SyntheticAudio:
    """Shift pitch by semitones while retaining the original duration."""
    if not np.isfinite(semitones):
        raise ValueError("semitones must be finite.")
    return pitch_shift_ratio(audio, 2 ** (semitones / 12), semitones=semitones)


def pitch_shift_ratio(
    audio: SyntheticAudio, ratio: float, *, semitones: float | None = None
) -> SyntheticAudio:
    """Shift pitch by a frequency ratio and restore duration with a phase vocoder."""
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("ratio must be finite and positive.")
    if np.isclose(ratio, 1.0):
        shifted = audio.samples.copy()
    else:
        resample_ratio = Fraction(1 / ratio).limit_denominator(10_000)
        changed_rate = signal.resample_poly(
            audio.samples,
            resample_ratio.numerator,
            resample_ratio.denominator,
            axis=0,
        )
        changed_audio = SyntheticAudio(
            changed_rate,
            audio.sample_rate,
            metadata=dict(audio.metadata),
        )
        shifted = time_stretch(changed_audio, ratio).samples
    return transformed_audio(
        audio,
        shifted,
        name="pitch_shift",
        parameters={"frequency_ratio": ratio, "semitones": semitones},
    )
