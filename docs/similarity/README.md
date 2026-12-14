# Similarity proof of concept

The similarity package is a small, experimental, in-memory comparison library.
It is not a search engine and does not index, persist, or upload audio.

Run the numerical tests with `make similarity-test`. Run all 45 pairwise
comparisons for the deterministic ten-signal sample set with
`make similarity-examples`. The command-line interface also compares existing
WAV files:

```sh
make similarity-cli SIMILARITY_ARGS="compare first.wav second.wav --mode all"
```

The public API is in `wavesearch.similarity`:

```python
from wavesearch.similarity import compare_all, create_representation
from wavesearch.synth import generate_sine

first = create_representation(generate_sine(440, 1))
second = create_representation(generate_sine(442, 1))
results = compare_all(first, second)
```

Every result uses scores from 0 to 1, where 1 is maximally similar.
`SimilarityResult.component_scores` exposes the intermediate comparisons.
Representations are lazy and cached on `WaveRepresentation`; input audio is
kept available in `AudioRepresentation`. Stereo inputs are downmixed to mono.

## Comparison assumptions

- **Exact:** combines centered waveform cross-correlation (50%), DWT
  coefficient cosine similarity (25%), and resized STFT magnitude cosine
  similarity (25%). Cross-correlation searches for a time offset; amplitudes
  are normalized by the correlation denominator. The two signals are resampled
  to the lower sample rate before comparison.
- **Structural:** combines DWT energy, DWT coefficient statistics, STFT
  frequency distribution, and fixed frequency-band energy into a global score.
  That score contributes 30%; a 64-bin temporal RMS profile contributes 70%,
  so global spectra alone do not decide the result. Cosine similarity makes
  these comparisons tolerant of volume changes.
- **Musical:** uses melody metadata when supplied by the synth, otherwise
  estimates a monophonic melody with frame-based autocorrelation. It combines
  pitch intervals (35%), contour (20%), rhythm (25%), and pitch (20%). Pitch
  and tempo comparisons are relative by default, and transposition/octave
  invariance can be configured through `compare_musical`.

The fallback pitch estimator targets simple monophonic signals, with practical
limits on pitch range and note timing. It is not a polyphonic transcription
system. The initial weights, STFT size, fixed frequency bands, resampling, and
interpolation choices are experimental defaults, not calibrated perceptual
metrics. Inspect component scores before interpreting an overall score.
