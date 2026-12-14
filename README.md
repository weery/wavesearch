# wavesearch

Tool for searching through audio using wavelets.

## Development setup

Requirements: Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), and GNU Make.

Run project commands through Make:

```sh
make help
make sync
make test
make check
```

`make check` runs linting, formatting checks, type checking, and tests. Use
`make format` to apply Ruff formatting, and `make build` to build the package.
Use `make cli`, `make gui`, or `make app` to launch an interface. The API is
available at `http://127.0.0.1:8000` and provides `/health` and interactive
documentation at `/docs`.

## Synthetic audio library

The reusable generators live in `wavesearch.synth` and produce deterministic
audio without recordings or AI services. Run `make synth-test` for its test
suite, `make synth-cli SYNTH_ARGS="--help"` to list CLI operations, or
`make synth-example-basic` to generate basic example WAV files. Run
`make synth-example-musical` for a collection of short instrument notes,
musical phrases, chords, and rhythm variations in
`datasets/generated/musical/`. See
[the synthesis documentation](./docs/synth/README.md).

The shared music-editor workflow is available through
`make music-cli MUSIC_ARGS="--help"`. For example, create a project, add a
track and note, then render it:

```sh
make music-cli MUSIC_ARGS="create demo --tempo 120"
make music-cli MUSIC_ARGS="track add <project-id> --name Piano --instrument piano"
make music-cli MUSIC_ARGS="note add <project-id> --track Piano --note C4 --duration-beats 1"
make music-cli MUSIC_ARGS="render <project-id> --output demo.wav"
```

Projects are persisted as JSON with separate WAV assets under
`.wavesearch/music-projects/` by default. Override this path with the
`WAVESEARCH_MUSIC_PROJECTS` environment variable or each command's
`--directory` option. Run `make music-test` for the music core and CLI tests.
The GUI Music editor tab provides project reopening and editing controls, and
the app exposes `/api/music` project endpoints. See
[the music editor guide](./docs/music/README.md) for the current scope.

The GUI's **Visualizers** tab loads WAV files and displays waveform, Fourier
spectrogram, CWT scalogram, DWT energy, and extracted audio features. Load a
second WAV to compare the pair in exact, structural, and musical modes. To keep
analysis responsive, each file is limited to its first 10 seconds and
downsampled to at most 8 kHz.

## Similarity proof of concept

The in-memory similarity package compares signals in exact, structural, and
musical modes. Run `make similarity-test` for its focused numerical tests or
`make similarity-examples` to generate ten seeded examples and print every
pairwise score plus the top matches. The examples and intermediate
representations are not saved.

To compare two WAV files from the CLI, run
`make similarity-cli SIMILARITY_ARGS="compare first.wav second.wav --mode all"`.
Choose `exact`, `structural`, or `musical` to show one mode. Scores range from
0 (dissimilar) to 1 (maximally similar). Musical pitch extraction is intended
for simple monophonic signals; it is not a polyphonic transcription system.
See [the similarity POC notes](./docs/similarity/README.md) for the comparison
assumptions and limitations.

## Interface integration tests

Run both interface integration suites with `make integration`, or run them
independently with `make gui-test` and `make app-test`. The GUI suite exercises
the native PyQt6 window with pytest-qt. The API suite starts FastAPI locally
and uses Playwright's API client to verify its HTTP endpoint; no browser
download is needed. Their makefiles are kept under the matching integration
test folders: run `make -C tests/integration/gui test` or
`make -C tests/integration/app test`.

For visible end-to-end checks, run `make integration-headed`, or run
`make gui-test-headed` and `make app-test-headed` separately. The GUI test
requires an interactive desktop session, pauses two seconds at each workflow
step, and saves staged screenshots under `test_results/`. The app test opens
Swagger UI in headed Chromium, so install the Playwright browser once with
`uv run --extra api-test python -m playwright install chromium`. Both headed
workflows save screenshots and their exported WAV sequence under
`test_results/`; the GUI flow also plays the consecutive notes.

The GUI workflow after adding its first note is shown here:

![Music editor after adding a note](./docs/images/gui-headed-05-note-added.png)

## Project layout

- `src/wavesearch/` — installable Python package
- `src/wavesearch/cli/` — Typer command-line interface
- `src/wavesearch/gui/` — PyQt6 desktop interface
- `src/wavesearch/app/` — FastAPI web application
- `src/wavesearch/synth/` — reusable synthetic audio generators and transforms
- `src/wavesearch/music/` — shared music project, editing, and rendering core
- `src/wavesearch/similarity/` — in-memory audio similarity proof of concept
- `tests/` — pytest test suite
- `tests/integration/` — interface-specific integration tests
- `headed_tests/` — visible desktop and headed-browser tests
- `pyproject.toml` — package metadata and tool configuration
- `Makefile` — development commands; `tests/integration/gui/Makefile` and
  `tests/integration/app/Makefile` — interface integration-test commands
