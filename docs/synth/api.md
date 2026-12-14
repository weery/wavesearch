# Python API reference

The supported import path is `wavesearch.synth`.

## Audio model

`SyntheticAudio(samples, sample_rate, channels=None, metadata={}, signal_id="")`
stores floating-point NumPy samples as `(frames, channels)`. One-dimensional
arrays become mono. It validates sample rate, shape, dtype, and finite values;
missing IDs are derived from sample rate, shape, and sample bytes.

## Generators

Import from `wavesearch.synth`:

- Oscillators/noise/sweeps: `generate_sine`, `generate_square`,
  `generate_triangle`, `generate_sawtooth`, `generate_noise`,
  `generate_white_noise`, `generate_pink_noise`, `generate_brown_noise`,
  `generate_linear_sweep`, `generate_logarithmic_sweep`, and
  `generate_exponential_sweep`.
- Musical/percussion/composition: `note_to_frequency`, `generate_note`,
  `generate_scale`, `generate_chord`, `generate_arpeggio`,
  `generate_harmonic_tone`, `generate_instrument_note`, `generate_kick`, `generate_snare`,
  `generate_hihat`, `generate_rhythm`, and `generate_composition`.
- Adversarial tools: pair constructors, `generate_wavelet_collision_candidates`,
  and `evaluate_wavelet_collision_candidate`.

Signals with random components use a deterministic seed by default (`0`).
Pass `seed=None` only when nondeterministic randomness is explicitly desired.

## Transformations and export

Transformation functions are also re-exported from `wavesearch.synth`.
They append their parameters to the source metadata's transformation history.
Use `save_wav` for PCM-16, PCM-24, or float WAV; PCM export rejects out-of-range
samples instead of clipping. `read_wav` imports a WAV as `SyntheticAudio`.

## Datasets

`DatasetBuilder(seed=42).add_basic_signals(100).build()` returns a
`SyntheticDataset`. Add musical, percussion, or adversarial examples with
`add_musical_signals`, `add_percussion_signals`, and `add_adversarial_pairs`.
`export("./datasets")` writes WAVs to `generated/` and the JSON manifest to
`manifests/`. Optional transformations can be supplied with
`with_transformations`.

The CLI command `waves-cli synth instrument-note OUTPUT --note A4
--instrument piano` writes a single instrument-like note to WAV. The GUI
provides a preset selector, and the FastAPI app exposes the equivalent
`POST /synth/instrument-note` endpoint; both accept piano, guitar, flute, and
violin presets.
