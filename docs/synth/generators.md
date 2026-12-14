# Generator reference

All generators return `SyntheticAudio`, preserve their input parameters in
metadata, and use a sample rate of 44,100 Hz unless specified otherwise.
Amplitudes are bounded to `[0, 1]`; frequency sweeps and oscillator partials
must remain below Nyquist.

## Oscillators and noise

- `generate_sine(frequency_hz, duration_seconds, amplitude=0.8, phase=0,
  sample_rate=44100, channels=1, seed=0)`
- `generate_square(...)` additionally accepts `duty_cycle=0.5`.
- `generate_triangle(...)` and `generate_sawtooth(...)` use SciPy's periodic
  waveform definitions.
- `generate_white_noise`, `generate_pink_noise`, `generate_brown_noise`, or
  `generate_noise(kind, ...)` accept a seed and an amplitude/RMS target.

Pink noise is an FFT-shaped finite white-noise sequence with approximately
`1/f` power. Brown noise is a cumulative sum of white noise with approximately
`1/f^2` power. If the requested noise RMS would exceed the sample peak limit,
the implementation globally scales the result and records the achieved RMS.

## Sweeps

- `generate_linear_sweep(start_frequency_hz, end_frequency_hz, duration_seconds, ...)`
  uses a linear frequency trajectory.
- `generate_logarithmic_sweep(...)` uses a geometric frequency trajectory.
- `generate_exponential_sweep(...)` is the same mathematical exponential
  trajectory under the alternate common name; it is not a distinct sweep law.

## Musical signals

- `note_to_frequency` accepts MIDI integers, note names such as `A4` or `F#5`,
  and positive floating-point frequency values. The default tuning reference
  is A4 = 440 Hz.
- `generate_note`, `generate_scale`, `generate_chord`, `generate_arpeggio`, and
  `generate_harmonic_tone` compose deterministic sine partials. Notes have
  configurable attack/release envelopes to reduce discontinuities.
- `generate_instrument_note(note, duration_seconds, instrument="piano", ...)`
  offers additive instrument-like presets: `piano`, `guitar`, `flute`, and
  `violin`. Each preset shapes partial levels, decay, attack/release, and (for
  sustained timbres) vibrato. These are deterministic mathematical
  approximations, not recordings or physically accurate instrument models.
  Partials above Nyquist are omitted. The chosen preset and parameters are
  retained in signal metadata and dataset manifests.
- Supported scales: major, natural minor, harmonic minor, major/minor
  pentatonic, and chromatic. Supported chords: major, minor, diminished,
  augmented, major seventh, minor seventh, and dominant seventh.

Generate and export a note with the CLI:

```powershell
uv run waves-cli synth instrument-note datasets/generated/flute-a4.wav --note A4 --instrument flute
```

## Percussion and compositions

`generate_kick`, `generate_snare`, and `generate_hihat` synthesize their sound
from oscillators, filtered noise, and decay envelopes. `generate_rhythm` accepts
BPM, a numerator/denominator time signature, bars, and beat-index event
patterns. `generate_composition` combines seeded melody, chords, bass, and
percussion with independent layer volumes; its output is a simple test passage,
not a model of sophisticated human composition.

## Intended use

Oscillators, sweeps, note frequencies, and controlled transformations are
intended for mathematical correctness tests. Noise, percussion, compositions,
and adversarial pairs are useful for indexing and similarity experiments.
