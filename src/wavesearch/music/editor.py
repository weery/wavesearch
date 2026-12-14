"""Framework-independent operations for arranging generated music."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Callable
from uuid import uuid4

import numpy as np

from wavesearch.music.clip import Clip
from wavesearch.music.project import MusicProject
from wavesearch.music.rendering import render_project
from wavesearch.music.track import Track
from wavesearch.synth import (
    INSTRUMENT_PRESETS,
    change_playback_rate,
    crop,
    fade_in,
    fade_out,
    generate_arpeggio,
    generate_chord,
    generate_instrument_note,
    generate_note,
    generate_rhythm,
    generate_scale,
    high_pass_filter,
    low_pass_filter,
    normalize,
    pitch_shift,
    resample_audio,
)
from wavesearch.synth.models import SyntheticAudio


class MusicEditor:
    """Create clips and arrange them in a shared music project."""

    def __init__(self, project: MusicProject) -> None:
        self.project = project

    def add_track(
        self,
        name: str,
        instrument: str = "piano",
        volume: float = 1.0,
    ) -> Track:
        """Add a track to the current project."""
        return self.project.add_track(name, instrument, volume)

    def add_audio_clip(
        self,
        track_id_or_name: str,
        audio: SyntheticAudio,
        start_beats: float = 0.0,
        volume: float = 1.0,
        source_metadata: dict[str, object] | None = None,
    ) -> Clip:
        """Add generated or imported audio to a track."""
        self._validate_position(start_beats)
        if not math.isfinite(volume) or not 0 <= volume <= 1:
            raise ValueError("clip volume must be within [0, 1].")
        if audio.sample_rate != self.project.sample_rate:
            audio = resample_audio(audio, self.project.sample_rate)
        clip = Clip(
            audio=audio,
            start_beats=start_beats,
            volume=volume,
            source_metadata=source_metadata or audio.metadata,
        )
        return self.project.get_track(track_id_or_name).add_clip(clip)

    def add_note(
        self,
        track_id_or_name: str,
        note: int | float | str,
        duration_beats: float,
        velocity: float = 0.8,
        start_beats: float = 0.0,
        instrument: str | None = None,
    ) -> Clip:
        """Generate a note with the synth module and append it to a track."""
        self._validate_duration(duration_beats)
        self._validate_position(start_beats)
        self._validate_velocity(velocity)
        track = self.project.get_track(track_id_or_name)
        selected_instrument = (instrument or track.instrument).lower()
        duration_seconds = duration_beats * self.project.seconds_per_beat
        if selected_instrument == "sine":
            audio = generate_note(
                note,
                duration_seconds,
                velocity,
                sample_rate=self.project.sample_rate,
            )
        else:
            audio = generate_instrument_note(
                note,
                duration_seconds,
                selected_instrument,
                velocity,
                sample_rate=self.project.sample_rate,
            )
        return self.add_audio_clip(
            track.track_id,
            audio,
            start_beats=start_beats,
            source_metadata={
                "kind": "note",
                "note": note,
                "instrument": selected_instrument,
                "duration_beats": duration_beats,
                "velocity": velocity,
            },
        )

    def add_chord(
        self,
        track_id_or_name: str,
        root_note: int | str,
        chord_type: str,
        duration_beats: float,
        velocity: float = 0.8,
        start_beats: float = 0.0,
    ) -> Clip:
        """Generate a chord with the existing synth chord generator."""
        self._validate_duration(duration_beats)
        self._validate_position(start_beats)
        self._validate_velocity(velocity)
        track = self.project.get_track(track_id_or_name)
        audio = generate_chord(
            root_note,
            chord_type,
            duration_seconds=duration_beats * self.project.seconds_per_beat,
            amplitude=velocity,
            sample_rate=self.project.sample_rate,
        )
        return self.add_audio_clip(
            track.track_id,
            audio,
            start_beats=start_beats,
            source_metadata={
                "kind": "chord",
                "root_note": root_note,
                "chord_type": chord_type,
                "instrument": track.instrument,
                "duration_beats": duration_beats,
                "velocity": velocity,
            },
        )

    def add_scale(
        self,
        track_id_or_name: str,
        root_note: int | str,
        scale_type: str,
        note_duration_beats: float,
        velocity: float = 0.8,
        start_beats: float = 0.0,
        octave_count: int = 1,
    ) -> Clip:
        """Create a scale sequence using the synth module's scale generator."""
        self._validate_duration(note_duration_beats)
        self._validate_position(start_beats)
        self._validate_velocity(velocity)
        track = self.project.get_track(track_id_or_name)
        audio = generate_scale(
            root_note,
            scale_type,
            octave_count=octave_count,
            note_duration_seconds=note_duration_beats * self.project.seconds_per_beat,
            amplitude=velocity,
            sample_rate=self.project.sample_rate,
        )
        return self.add_audio_clip(
            track.track_id,
            audio,
            start_beats=start_beats,
            source_metadata={
                "kind": "scale",
                "root_note": root_note,
                "scale_type": scale_type,
                "note_duration_beats": note_duration_beats,
                "octave_count": octave_count,
                "instrument": track.instrument,
                "velocity": velocity,
            },
        )

    def add_arpeggio(
        self,
        track_id_or_name: str,
        root_note: int | str,
        chord_type: str,
        note_duration_beats: float,
        velocity: float = 0.8,
        start_beats: float = 0.0,
        direction: str = "ascending",
    ) -> Clip:
        """Create an arpeggio sequence using the synth module's generator."""
        self._validate_duration(note_duration_beats)
        self._validate_position(start_beats)
        self._validate_velocity(velocity)
        track = self.project.get_track(track_id_or_name)
        audio = generate_arpeggio(
            root_note,
            chord_type,
            note_duration_seconds=note_duration_beats * self.project.seconds_per_beat,
            direction=direction,
            amplitude=velocity,
            sample_rate=self.project.sample_rate,
        )
        return self.add_audio_clip(
            track.track_id,
            audio,
            start_beats=start_beats,
            source_metadata={
                "kind": "arpeggio",
                "root_note": root_note,
                "chord_type": chord_type,
                "direction": direction,
                "note_duration_beats": note_duration_beats,
                "instrument": track.instrument,
                "velocity": velocity,
            },
        )

    def add_rhythm(
        self,
        track_id_or_name: str,
        bars: int = 1,
        start_beats: float = 0.0,
        seed: int | None = 0,
    ) -> Clip:
        """Create a percussion sequence using the project's tempo and meter."""
        self._validate_position(start_beats)
        track = self.project.get_track(track_id_or_name)
        audio = generate_rhythm(
            bpm=self.project.tempo,
            time_signature=self.project.time_signature,
            bars=bars,
            sample_rate=self.project.sample_rate,
            seed=seed,
        )
        return self.add_audio_clip(
            track.track_id,
            audio,
            start_beats=start_beats,
            source_metadata={
                "kind": "rhythm",
                "bars": bars,
                "tempo": self.project.tempo,
                "time_signature": list(self.project.time_signature),
                "seed": seed,
            },
        )

    def add_silence(
        self,
        track_id_or_name: str,
        duration_beats: float,
        start_beats: float = 0.0,
    ) -> Clip:
        """Add an explicit silent clip to preserve spacing in an arrangement."""
        self._validate_duration(duration_beats)
        self._validate_position(start_beats)
        frame_count = round(
            duration_beats * self.project.seconds_per_beat * self.project.sample_rate
        )
        audio = SyntheticAudio(
            np.zeros((max(frame_count, 1), 1), dtype=np.float32),
            sample_rate=self.project.sample_rate,
            metadata={"generator": "silence"},
        )
        return self.add_audio_clip(
            track_id_or_name,
            audio,
            start_beats=start_beats,
            source_metadata={
                "kind": "silence",
                "duration_beats": duration_beats,
            },
        )

    def move_clip(
        self, track_id_or_name: str, clip_id: str, start_beats: float
    ) -> Clip:
        """Move a clip to a new beat position."""
        self._validate_position(start_beats)
        clip = self.project.get_track(track_id_or_name).get_clip(clip_id)
        clip.start_beats = start_beats
        return clip

    def duplicate_clip(
        self,
        track_id_or_name: str,
        clip_id: str,
        offset_beats: float = 0.0,
    ) -> Clip:
        """Duplicate a clip while retaining its audio and provenance."""
        if not math.isfinite(offset_beats):
            raise ValueError("offset_beats must be finite.")
        track = self.project.get_track(track_id_or_name)
        source = track.get_clip(clip_id)
        duplicate = replace(
            source,
            start_beats=source.start_beats + offset_beats,
            clip_id=str(uuid4()),
        )
        if duplicate.start_beats < 0:
            raise ValueError("Duplicated clip position cannot be negative.")
        return track.add_clip(duplicate)

    def repeat_clip(
        self,
        track_id_or_name: str,
        clip_id: str,
        count: int,
    ) -> list[Clip]:
        """Create ``count`` repeats after the original clip."""
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("count must be a non-negative integer.")
        track = self.project.get_track(track_id_or_name)
        source = track.get_clip(clip_id)
        duration_beats = source.duration_beats(self.project)
        return [
            self.duplicate_clip(
                track.track_id,
                clip_id,
                offset_beats=duration_beats * index,
            )
            for index in range(1, count + 1)
        ]

    def remove_clip(self, track_id_or_name: str, clip_id: str) -> Clip:
        """Remove and return a clip."""
        return self.project.get_track(track_id_or_name).remove_clip(clip_id)

    def set_clip_volume(
        self, track_id_or_name: str, clip_id: str, volume: float
    ) -> Clip:
        """Set a clip's linear gain."""
        if not math.isfinite(volume) or not 0 <= volume <= 1:
            raise ValueError("clip volume must be within [0, 1].")
        clip = self.project.get_track(track_id_or_name).get_clip(clip_id)
        clip.volume = volume
        return clip

    def set_track_volume(self, track_id_or_name: str, volume: float) -> Track:
        """Set a track's linear gain."""
        if not math.isfinite(volume) or not 0 <= volume <= 1:
            raise ValueError("track volume must be within [0, 1].")
        track = self.project.get_track(track_id_or_name)
        track.volume = volume
        return track

    def set_track_muted(self, track_id_or_name: str, muted: bool) -> Track:
        """Set a track's mute state."""
        if not isinstance(muted, bool):
            raise TypeError("muted must be a boolean.")
        track = self.project.get_track(track_id_or_name)
        track.muted = muted
        return track

    def set_track_instrument(self, track_id_or_name: str, instrument: str) -> Track:
        """Select a supported synth instrument for a track."""
        selected = instrument.strip().lower()
        if selected not in {"sine", *INSTRUMENT_PRESETS, "percussion"}:
            supported = ", ".join(("sine", *INSTRUMENT_PRESETS, "percussion"))
            raise ValueError(
                f"Unsupported instrument {instrument!r}; choose from {supported}."
            )
        track = self.project.get_track(track_id_or_name)
        track.instrument = selected
        return track

    def fade_clip_in(
        self, track_id_or_name: str, clip_id: str, duration_seconds: float
    ) -> Clip:
        """Apply the synth module's linear fade-in operation."""
        return self._transform_clip(
            track_id_or_name,
            clip_id,
            "fade_in",
            {"duration_seconds": duration_seconds},
            lambda audio: fade_in(audio, duration_seconds),
        )

    def fade_clip_out(
        self, track_id_or_name: str, clip_id: str, duration_seconds: float
    ) -> Clip:
        """Apply the synth module's linear fade-out operation."""
        return self._transform_clip(
            track_id_or_name,
            clip_id,
            "fade_out",
            {"duration_seconds": duration_seconds},
            lambda audio: fade_out(audio, duration_seconds),
        )

    def trim_clip(
        self,
        track_id_or_name: str,
        clip_id: str,
        start_seconds: float,
        end_seconds: float,
    ) -> Clip:
        """Trim a clip to a half-open interval in seconds."""
        return self._transform_clip(
            track_id_or_name,
            clip_id,
            "crop",
            {"start_seconds": start_seconds, "end_seconds": end_seconds},
            lambda audio: crop(audio, start_seconds, end_seconds),
        )

    def change_clip_playback_rate(
        self, track_id_or_name: str, clip_id: str, rate: float
    ) -> Clip:
        """Change clip speed and pitch together using the synth transformation."""
        return self._transform_clip(
            track_id_or_name,
            clip_id,
            "change_playback_rate",
            {"rate": rate},
            lambda audio: change_playback_rate(audio, rate),
        )

    def transpose_clip(
        self, track_id_or_name: str, clip_id: str, semitones: float
    ) -> Clip:
        """Shift clip pitch while retaining its duration."""
        return self._transform_clip(
            track_id_or_name,
            clip_id,
            "pitch_shift",
            {"semitones": semitones},
            lambda audio: pitch_shift(audio, semitones),
        )

    def normalize_clip(
        self, track_id_or_name: str, clip_id: str, target_peak: float = 1.0
    ) -> Clip:
        """Normalize the peak level of a clip."""
        return self._transform_clip(
            track_id_or_name,
            clip_id,
            "normalize",
            {"target_peak": target_peak},
            lambda audio: normalize(audio, target_peak),
        )

    def filter_clip(
        self,
        track_id_or_name: str,
        clip_id: str,
        kind: str,
        cutoff_hz: float,
    ) -> Clip:
        """Apply a low-pass or high-pass Butterworth filter to a clip."""
        filters = {
            "low": low_pass_filter,
            "high": high_pass_filter,
        }
        filter_kind = kind.lower()
        if filter_kind not in filters:
            raise ValueError("kind must be 'low' or 'high'.")
        operation = f"{filter_kind}_pass_filter"
        return self._transform_clip(
            track_id_or_name,
            clip_id,
            operation,
            {"cutoff_hz": cutoff_hz},
            lambda audio: filters[filter_kind](audio, cutoff_hz),
        )

    def reverse_clip(self, track_id_or_name: str, clip_id: str) -> Clip:
        """Reverse the samples of a clip without changing its duration."""
        clip = self.project.get_track(track_id_or_name).get_clip(clip_id)
        original = clip.audio
        metadata = dict(original.metadata)
        metadata["transformations"] = [
            *metadata.get("transformations", []),
            {"name": "reverse", "parameters": {}},
        ]
        clip.audio = SyntheticAudio(
            original.samples[::-1].copy(),
            sample_rate=original.sample_rate,
            metadata=metadata,
        )
        self._record_edit(clip, "reverse", {})
        return clip

    def quantize_clip(
        self,
        track_id_or_name: str,
        clip_id: str,
        subdivision: float = 0.25,
    ) -> Clip:
        """Align a clip's start position to the nearest beat subdivision."""
        if not math.isfinite(subdivision) or subdivision <= 0:
            raise ValueError("subdivision must be finite and positive.")
        clip = self.project.get_track(track_id_or_name).get_clip(clip_id)
        clip.start_beats = round(clip.start_beats / subdivision) * subdivision
        return clip

    def render(self) -> SyntheticAudio:
        """Render the current project to a `SyntheticAudio` mix."""
        return render_project(self.project)

    def _transform_clip(
        self,
        track_id_or_name: str,
        clip_id: str,
        operation: str,
        parameters: dict[str, float],
        transform: Callable[[SyntheticAudio], SyntheticAudio],
    ) -> Clip:
        clip = self.project.get_track(track_id_or_name).get_clip(clip_id)
        clip.audio = transform(clip.audio)
        self._record_edit(clip, operation, parameters)
        return clip

    @staticmethod
    def _record_edit(clip: Clip, operation: str, parameters: dict[str, float]) -> None:
        edits = clip.source_metadata.setdefault("edits", [])
        edits.append({"operation": operation, "parameters": parameters})

    @staticmethod
    def _validate_duration(duration_beats: float) -> None:
        if (
            isinstance(duration_beats, bool)
            or not math.isfinite(duration_beats)
            or duration_beats <= 0
        ):
            raise ValueError("duration_beats must be finite and positive.")

    @staticmethod
    def _validate_position(start_beats: float) -> None:
        if (
            isinstance(start_beats, bool)
            or not math.isfinite(start_beats)
            or start_beats < 0
        ):
            raise ValueError("start_beats must be finite and non-negative.")

    @staticmethod
    def _validate_velocity(velocity: float) -> None:
        if (
            isinstance(velocity, bool)
            or not math.isfinite(velocity)
            or not 0 <= velocity <= 1
        ):
            raise ValueError("velocity must be within [0, 1].")
