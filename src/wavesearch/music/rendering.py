"""Deterministic rendering of music projects to shared synthetic audio."""

from __future__ import annotations

import math

import numpy as np

from wavesearch.music.project import MusicProject
from wavesearch.synth.models import SyntheticAudio


def render_project(project: MusicProject) -> SyntheticAudio:
    """Mix project clips at their beat positions and prevent unintended clipping."""
    total_frames = int(math.ceil(project.total_duration_seconds * project.sample_rate))
    if total_frames <= 0:
        raise ValueError("Cannot render a project without audio clips.")
    channel_counts = {
        clip.audio.channels
        for track in project.tracks
        for clip in track.clips
        if not track.muted
        and track.volume > 0
        and clip.volume > 0
        and clip.audio.channels is not None
    }
    if not channel_counts:
        channel_counts = {
            clip.audio.channels
            for track in project.tracks
            for clip in track.clips
            if clip.audio.channels is not None
        }
    channels = max(channel_counts, default=1)
    if any(count not in (1, channels) for count in channel_counts):
        raise ValueError("Tracks with incompatible channel counts cannot be mixed.")

    mix = np.zeros((total_frames, channels), dtype=np.float64)
    for track in project.tracks:
        if track.muted or track.volume == 0:
            continue
        for clip in track.clips:
            if clip.volume == 0:
                continue
            if clip.audio.sample_rate != project.sample_rate:
                raise ValueError(
                    f"Clip {clip.clip_id} sample rate does not match the project."
                )
            start = int(
                round(clip.start_beats * project.seconds_per_beat * project.sample_rate)
            )
            end = min(total_frames, start + clip.audio.samples.shape[0])
            samples = clip.audio.samples[: end - start].astype(np.float64, copy=False)
            if samples.shape[1] == 1 and channels > 1:
                samples = np.repeat(samples, channels, axis=1)
            mix[start:end] += samples * track.volume * clip.volume

    peak = float(np.max(np.abs(mix)))
    limiter_gain = 1.0 if peak <= 1.0 else 1.0 / peak
    mix *= limiter_gain
    return SyntheticAudio(
        mix.astype(np.float32),
        sample_rate=project.sample_rate,
        metadata={
            "generator": "music_project_render",
            "project_id": project.project_id,
            "project_name": project.name,
            "tempo": project.tempo,
            "time_signature": list(project.time_signature),
            "track_count": len(project.tracks),
            "limiter_gain": limiter_gain,
        },
    )
