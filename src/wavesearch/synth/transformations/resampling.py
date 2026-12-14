"""Sample-rate conversion with explicit output-length correction."""

from fractions import Fraction

import numpy as np
from scipy import signal

from wavesearch.synth.models import SyntheticAudio
from wavesearch.synth.transformations.base import transformed_audio


def resample_audio(audio: SyntheticAudio, target_sample_rate: int) -> SyntheticAudio:
    """Resample audio and preserve duration to within one output sample."""
    if (
        isinstance(target_sample_rate, bool)
        or not isinstance(target_sample_rate, int)
        or target_sample_rate <= 0
    ):
        raise ValueError("target_sample_rate must be a positive integer.")
    if target_sample_rate == audio.sample_rate:
        output = audio.samples.copy()
    else:
        ratio = Fraction(target_sample_rate, audio.sample_rate)
        output = signal.resample_poly(
            audio.samples, ratio.numerator, ratio.denominator, axis=0
        )
        expected_length = int(
            round(audio.samples.shape[0] * target_sample_rate / audio.sample_rate)
        )
        if output.shape[0] > expected_length:
            output = output[:expected_length]
        elif output.shape[0] < expected_length:
            output = np.pad(output, ((0, expected_length - output.shape[0]), (0, 0)))
    return transformed_audio(
        audio,
        output,
        name="resample",
        parameters={
            "source_sample_rate": audio.sample_rate,
            "target_sample_rate": target_sample_rate,
        },
        sample_rate=target_sample_rate,
    )
