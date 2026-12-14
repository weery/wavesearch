# Dataset manifest format

Dataset manifests are JSON files with `schema_version: 1`. WAV files are stored
separately under `generated/`; manifests are stored under `manifests/`.
Each signal's `filename` is relative to the manifest's directory, for example
`../generated/sine_00000.wav`.

The root object contains:

- `dataset_id`, `seed`, and `sample_rate`
- dataset-level metadata such as configured duration and amplitude ranges
- `signals`, with IDs, relative filenames, generator names, original
  parameters, transformation history, sample rate, channels, duration, and
  pair relationships
- `relationships`, describing paired adversarial examples

Instrument-note signals use the generator name `instrument_note`; their
`parameters` include the selected `instrument` preset (`piano`, `guitar`,
`flute`, or `violin`) alongside the note and synthesis settings. WAV files
contain only the samples, so use the manifest to identify how each note was
generated.

`load_manifest` validates that a JSON object contains an integer schema
version. Consumers should reject unsupported versions rather than assume
future schema compatibility.
