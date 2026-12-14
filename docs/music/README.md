# WAVES music editor

The shared music editor lives in `wavesearch.music`. It uses the existing
`wavesearch.synth` generators and returns the same `SyntheticAudio` model.
Projects arrange clips by beat position; the renderer converts beat positions
to samples using project tempo and meter. Clips retain their generated WAV
assets separately from project JSON.

## CLI

Projects are saved in `.wavesearch/music-projects/` by default. Set
`WAVESEARCH_MUSIC_PROJECTS` or pass `--directory` to use another location.

```sh
make music-cli MUSIC_ARGS="create demo --tempo 120"
make music-cli MUSIC_ARGS="track add <project-id> --name Piano --instrument piano"
make music-cli MUSIC_ARGS="note add <project-id> --track Piano --note C4 --duration-beats 1"
make music-cli MUSIC_ARGS="chord add <project-id> --track Piano --root-note C4 --chord-type major"
make music-cli MUSIC_ARGS="scale add <project-id> --track Piano --root-note C4"
make music-cli MUSIC_ARGS="arpeggio add <project-id> --track Piano --root-note G3"
make music-cli MUSIC_ARGS="tracks <project-id>"
make music-cli MUSIC_ARGS="render <project-id> --output demo.wav --subtype PCM_24"
```

`sine` is available as a track instrument; the instrument-note presets are
`piano`, `guitar`, `flute`, and `violin`. Chords use the synth module's
existing chord generator. Use `music rhythm add` for seeded percussion, and
`music clip --help` for move, duplicate, repeat, quantize, remove, and basic
audio-edit commands. `music instruments` lists available track choices.

## API

The FastAPI application exposes project operations below `/api/music`:

- `POST /projects`, `GET /projects`, `GET /projects/{project_id}`,
  `PATCH /projects/{project_id}`, `DELETE /projects/{project_id}`
- `POST /projects/{project_id}/tracks`,
  `PATCH /projects/{project_id}/tracks/{track_id}`,
  `DELETE /projects/{project_id}/tracks/{track_id}`
- `POST /projects/{project_id}/tracks/{track_id}/notes`
- `POST /projects/{project_id}/tracks/{track_id}/chords`
- `POST /projects/{project_id}/tracks/{track_id}/scales`,
  `/arpeggios`, and `/rhythms`
- `PATCH /projects/{project_id}/clips/{clip_id}`,
  `DELETE /projects/{project_id}/clips/{clip_id}`,
  `POST /projects/{project_id}/clips/{clip_id}/repeat`,
  `POST /projects/{project_id}/clips/{clip_id}/operations`
- `POST /projects/{project_id}/render`,
  `POST /projects/{project_id}/export?subtype=PCM_16`

Request and response models are defined in the API router. Routes persist
projects and delegate synthesis and rendering to `wavesearch.music`.

## GUI and current scope

The PyQt application has a Music editor tab for creating a project, adding
instrument tracks, notes, chords, scales, arpeggios, and seeded rhythms. It
lists saved projects for reopening, applies tempo and time-signature changes,
and saves edits automatically (with an explicit Save project action). Users
can view, move, quantize, transpose, duplicate, and remove clips; set track
volume and mute; and apply basic audio edits. The workspace also provides
play/pause/resume/stop/restart controls, a playback-position display, and WAV
export in PCM_16, PCM_24, or FLOAT encoding. Playback uses the computer's
default audio output and reports an error if it does not support the project's
sample rate or channel count. Existing synthesis UI remains available in its
own tab.

This is a basic editor, not a DAW. Audio import, tempo-aware time-stretching,
and advanced transformations are not implemented yet. Project positions are
in beats, while clip source durations remain in seconds; changing tempo
repositions clips on the timeline but does not time-stretch their audio.
