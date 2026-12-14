import numpy as np
import pytest

from wavesearch.music import MusicEditor, MusicProject


def test_editor_generates_notes_and_chords_through_synth() -> None:
    project = MusicProject("test-song", tempo=120, sample_rate=8_000)
    editor = MusicEditor(project)
    piano = editor.add_track("Piano", instrument="piano")
    chords = editor.add_track("Chords", instrument="piano")

    note = editor.add_note(
        piano.track_id,
        "C4",
        duration_beats=1,
        velocity=0.6,
        start_beats=0,
    )
    chord = editor.add_chord(
        chords.track_id,
        "A3",
        "minor",
        duration_beats=2,
        start_beats=2,
    )
    rendered = editor.render()

    assert note.audio.metadata["generator"] == "instrument_note"
    assert note.audio.metadata["parameters"]["instrument"] == "piano"
    assert chord.audio.metadata["generator"] == "chord"
    assert rendered.sample_rate == 8_000
    assert rendered.samples.shape == (16_000, 1)
    assert np.any(rendered.samples[:4_000])
    assert np.any(rendered.samples[8_000:])
    assert rendered.peak_amplitude <= 1


def test_editor_quantizes_moves_and_duplicates_clips() -> None:
    editor = MusicEditor(MusicProject("arrangement", sample_rate=8_000))
    track = editor.add_track("Piano")
    clip = editor.add_note(track.track_id, "A4", 0.5, start_beats=0.66)

    editor.quantize_clip(track.track_id, clip.clip_id, subdivision=0.25)
    assert clip.start_beats == pytest.approx(0.75)
    duplicate = editor.duplicate_clip(track.track_id, clip.clip_id, offset_beats=1.0)
    editor.move_clip(track.track_id, clip.clip_id, 0.74)

    assert clip.start_beats == pytest.approx(0.74)
    assert duplicate.start_beats == pytest.approx(1.75)
    assert duplicate.clip_id != clip.clip_id
    assert duplicate.audio is clip.audio


def test_renderer_respects_track_mute_and_volume() -> None:
    editor = MusicEditor(MusicProject("mute-test", sample_rate=8_000))
    track = editor.add_track("Muted", volume=0.5)
    editor.add_note(track.track_id, "A4", 1)
    track.muted = True

    rendered = editor.render()

    np.testing.assert_array_equal(rendered.samples, np.zeros_like(rendered.samples))


def test_editor_rejects_invalid_timeline_and_velocity() -> None:
    editor = MusicEditor(MusicProject("validation", sample_rate=8_000))
    track = editor.add_track("Piano")

    with pytest.raises(ValueError, match="start_beats"):
        editor.add_note(track.track_id, "A4", 1, start_beats=-0.1)
    with pytest.raises(ValueError, match="velocity"):
        editor.add_note(track.track_id, "A4", 1, velocity=1.1)


def test_editor_adds_scale_arpeggio_and_deterministic_rhythm_clips() -> None:
    editor = MusicEditor(MusicProject("sequences", tempo=120, sample_rate=8_000))
    melody = editor.add_track("Melody", instrument="flute")
    drums = editor.add_track("Drums", instrument="percussion")

    scale = editor.add_scale(melody.track_id, "C4", "major", 0.25)
    arpeggio = editor.add_arpeggio(melody.track_id, "G3", "major", 0.25, start_beats=4)
    rhythm = editor.add_rhythm(drums.track_id, bars=1, seed=18)

    assert scale.audio.metadata["generator"] == "scale"
    assert arpeggio.audio.metadata["generator"] == "arpeggio"
    assert rhythm.audio.metadata["generator"] == "rhythm"
    assert rhythm.audio.duration_seconds == pytest.approx(2.0)
    assert rhythm.source_metadata["seed"] == 18


def test_editor_supports_clip_repetition_and_basic_audio_edits() -> None:
    editor = MusicEditor(MusicProject("clip-edits", sample_rate=8_000))
    track = editor.add_track("Piano")
    clip = editor.add_note(track.track_id, "A4", duration_beats=1)

    repeats = editor.repeat_clip(track.track_id, clip.clip_id, count=2)
    editor.fade_clip_in(track.track_id, clip.clip_id, 0.05)
    editor.transpose_clip(track.track_id, clip.clip_id, 2)
    editor.trim_clip(track.track_id, clip.clip_id, 0.05, 0.4)
    editor.reverse_clip(track.track_id, clip.clip_id)
    editor.set_clip_volume(track.track_id, clip.clip_id, 0.5)

    assert len(repeats) == 2
    assert [item.start_beats for item in repeats] == pytest.approx([1, 2])
    assert clip.audio.duration_seconds == pytest.approx(0.35)
    assert clip.volume == 0.5
    assert [entry["operation"] for entry in clip.source_metadata["edits"]] == [
        "fade_in",
        "pitch_shift",
        "crop",
        "reverse",
    ]
