# Transformation reference

Transformations accept and return `SyntheticAudio` and append their name and
parameters to the transformation history in metadata.

## Amplitude and noise

- `gain` applies a linear multiplier; it does not silently clip.
- `normalize` applies an explicit peak target in `(0, 1]`.
- `adjust_dynamic_range` applies a memoryless peak compressor.
- `fade_in` and `fade_out` apply linear envelopes.
- `add_white_noise`, `add_pink_noise`, and `add_brown_noise` mix seeded noise.
- `add_noise_at_snr` derives noise RMS from the input RMS and requested dB SNR.
  A global peak limiter, when required, scales signal and noise together.

## Filtering, pitch, time, and sample rate

- `low_pass_filter`, `high_pass_filter`, `band_pass_filter`, and `notch_filter`
  use SciPy IIR filters with zero-phase filtering for ordinary clips.
- `pitch_shift` and `pitch_shift_ratio` change pitch while restoring the
  original duration with a phase vocoder.
- `time_stretch` uses a phase vocoder to change duration without intentionally
  changing pitch. Phase-vocoder processing can smear transients and is
  computationally more expensive than resampling.
- `change_playback_rate` changes both speed and pitch.
- `crop` extracts a half-open time interval; `pad` adds silence.
- `resample_audio` uses polyphase resampling and corrects output length to the
  nearest expected sample count.

These algorithms are intended for deterministic test fixtures, not transparent
studio mastering. Check spectral and transient behavior for the target use.
