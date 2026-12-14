"""Transformations that preserve synthetic audio provenance."""

from wavesearch.synth.transformations.amplitude import (
    adjust_dynamic_range,
    fade_in,
    fade_out,
    gain,
    normalize,
)
from wavesearch.synth.transformations.filtering import (
    band_pass_filter,
    high_pass_filter,
    low_pass_filter,
    notch_filter,
)
from wavesearch.synth.transformations.noise import (
    add_brown_noise,
    add_noise,
    add_noise_at_snr,
    add_pink_noise,
    add_white_noise,
)
from wavesearch.synth.transformations.pitch import pitch_shift, pitch_shift_ratio
from wavesearch.synth.transformations.resampling import resample_audio
from wavesearch.synth.transformations.time import (
    change_playback_rate,
    crop,
    pad,
    time_stretch,
)

__all__ = [
    "add_brown_noise",
    "add_noise",
    "add_noise_at_snr",
    "add_pink_noise",
    "add_white_noise",
    "adjust_dynamic_range",
    "band_pass_filter",
    "change_playback_rate",
    "crop",
    "fade_in",
    "fade_out",
    "gain",
    "high_pass_filter",
    "low_pass_filter",
    "normalize",
    "notch_filter",
    "pad",
    "pitch_shift",
    "pitch_shift_ratio",
    "resample_audio",
    "time_stretch",
]
