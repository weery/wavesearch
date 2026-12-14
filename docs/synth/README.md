# Synthetic audio generation

The reusable library is available as `wavesearch.synth`, under the existing
`src/wavesearch` source package. It generates numerical audio samples locally;
it does not use recordings, AI models, or remote services.

## Setup and common commands

Install the project's dependencies and run the test suite with:

```sh
make sync
make synth-test
make check
```

The CLI is the simplest way to generate an output file:

```sh
make cli
make synth-cli SYNTH_ARGS="sine tone.wav --frequency-hz 440"
```

Use `make synth-cli SYNTH_ARGS="--help"` to list available generator and
transformation commands.

## Python API

```python
from wavesearch.synth import generate_sine, save_wav

tone = generate_sine(
    frequency_hz=440,
    duration_seconds=2,
    amplitude=0.6,
    sample_rate=44_100,
    seed=42,
)
save_wav(tone, "tone.wav")
```

`SyntheticAudio.samples` is a finite floating-point NumPy array with shape
`(frames, channels)`. Generators default to mono and can produce duplicated
stereo channels where a `channels` option is available. `signal_id` is derived
from sample rate and sample bytes, so identical samples have a stable ID.

See [generators.md](./generators.md), [transformations.md](./transformations.md),
[api.md](./api.md), [manifests.md](./manifests.md), and
[adversarial.md](./adversarial.md) for parameters and implementation details.
