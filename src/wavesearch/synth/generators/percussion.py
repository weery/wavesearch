"""Procedurally generated percussion and rhythm patterns."""

import numpy as np
from scipy import signal

from wavesearch.synth.generators.base import (
    make_audio,
    validate_amplitude,
    validate_duration,
)
from wavesearch.synth.generators.noise import generate_white_noise
from wavesearch.synth.models import SyntheticAudio


def _scale_peak(samples: np.ndarray, amplitude: float) -> np.ndarray:
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    return samples * (amplitude / peak) if peak > 0 else samples


def generate_kick(
    duration_seconds: float = 0.5,
    amplitude: float = 0.9,
    sample_rate: int = 44_100,
    start_frequency_hz: float = 150.0,
    end_frequency_hz: float = 45.0,
    frequency_decay: float = 18.0,
    amplitude_decay: float = 8.0,
    seed: int | None = 0,
) -> SyntheticAudio:
    """Generate a kick from a decaying sine body and falling pitch."""
    frame_count = validate_duration(duration_seconds, sample_rate)
    validate_amplitude(amplitude)
    nyquist = sample_rate / 2
    if not 0 < end_frequency_hz <= start_frequency_hz < nyquist:
        raise ValueError("Kick frequencies must be positive and below Nyquist.")
    if frequency_decay <= 0 or amplitude_decay <= 0:
        raise ValueError("Decay rates must be positive.")
    times = np.arange(frame_count, dtype=np.float64) / sample_rate
    frequency = end_frequency_hz + (start_frequency_hz - end_frequency_hz) * np.exp(
        -frequency_decay * times
    )
    phase = 2 * np.pi * np.cumsum(frequency) / sample_rate
    body = np.sin(phase) * np.exp(-amplitude_decay * times)
    samples = _scale_peak(body, amplitude)
    return make_audio(
        samples,
        sample_rate=sample_rate,
        metadata={
            "generator": "kick",
            "parameters": {
                "duration_seconds": duration_seconds,
                "amplitude": amplitude,
                "sample_rate": sample_rate,
                "start_frequency_hz": start_frequency_hz,
                "end_frequency_hz": end_frequency_hz,
                "frequency_decay": frequency_decay,
                "amplitude_decay": amplitude_decay,
                "seed": seed,
            },
        },
    )


def generate_snare(
    duration_seconds: float = 0.35,
    amplitude: float = 0.8,
    sample_rate: int = 44_100,
    decay: float = 14.0,
    tone_frequency_hz: float = 190.0,
    noise_mix: float = 0.75,
    seed: int | None = 0,
) -> SyntheticAudio:
    """Generate a snare from a tonal body and filtered seeded noise."""
    frame_count = validate_duration(duration_seconds, sample_rate)
    validate_amplitude(amplitude)
    if decay <= 0 or not 0 <= noise_mix <= 1:
        raise ValueError("decay must be positive and noise_mix must be in [0, 1].")
    if not 0 < tone_frequency_hz < sample_rate / 2:
        raise ValueError("tone_frequency_hz must be below Nyquist.")
    noise = generate_white_noise(
        duration_seconds, amplitude=1.0, sample_rate=sample_rate, seed=seed
    ).samples[:, 0]
    cutoff = min(8_000.0, sample_rate * 0.45)
    sos = signal.butter(2, cutoff, btype="highpass", fs=sample_rate, output="sos")
    noise_component = signal.sosfilt(sos, noise)
    times = np.arange(frame_count, dtype=np.float64) / sample_rate
    envelope = np.exp(-decay * times)
    tone = np.sin(2 * np.pi * tone_frequency_hz * times)
    combined = ((1 - noise_mix) * tone + noise_mix * noise_component) * envelope
    return make_audio(
        _scale_peak(combined, amplitude),
        sample_rate=sample_rate,
        metadata={
            "generator": "snare",
            "parameters": {
                "duration_seconds": duration_seconds,
                "amplitude": amplitude,
                "sample_rate": sample_rate,
                "decay": decay,
                "tone_frequency_hz": tone_frequency_hz,
                "noise_mix": noise_mix,
                "seed": seed,
            },
        },
    )


def generate_hihat(
    duration_seconds: float = 0.12,
    amplitude: float = 0.45,
    sample_rate: int = 44_100,
    decay: float = 35.0,
    bandpass: bool = True,
    seed: int | None = 0,
) -> SyntheticAudio:
    """Generate a hi-hat from high-frequency noise and an exponential decay."""
    frame_count = validate_duration(duration_seconds, sample_rate)
    validate_amplitude(amplitude)
    if decay <= 0:
        raise ValueError("decay must be positive.")
    noise = generate_white_noise(
        duration_seconds, amplitude=1.0, sample_rate=sample_rate, seed=seed
    ).samples[:, 0]
    if bandpass:
        high = min(6_000.0, sample_rate * 0.3)
        low = min(14_000.0, sample_rate * 0.45)
        sos = signal.butter(
            3, (high, low), btype="bandpass", fs=sample_rate, output="sos"
        )
        noise = signal.sosfilt(sos, noise)
    times = np.arange(frame_count, dtype=np.float64) / sample_rate
    samples = noise * np.exp(-decay * times)
    return make_audio(
        _scale_peak(samples, amplitude),
        sample_rate=sample_rate,
        metadata={
            "generator": "hihat",
            "parameters": {
                "duration_seconds": duration_seconds,
                "amplitude": amplitude,
                "sample_rate": sample_rate,
                "decay": decay,
                "bandpass": bandpass,
                "seed": seed,
            },
        },
    )


def generate_rhythm(
    bpm: float = 120.0,
    time_signature: tuple[int, int] = (4, 4),
    bars: int = 1,
    sample_rate: int = 44_100,
    patterns: dict[str, list[int]] | None = None,
    layer_amplitudes: dict[str, float] | None = None,
    seed: int | None = 0,
) -> SyntheticAudio:
    """Generate a kick/snare/hi-hat rhythm from beat-index event patterns."""
    if not np.isfinite(bpm) or bpm <= 0:
        raise ValueError("bpm must be finite and positive.")
    if (
        len(time_signature) != 2
        or time_signature[0] <= 0
        or time_signature[1] <= 0
        or time_signature[1] & (time_signature[1] - 1)
    ):
        raise ValueError(
            "time_signature must contain a positive power-of-two denominator."
        )
    if isinstance(bars, bool) or not isinstance(bars, int) or bars < 1:
        raise ValueError("bars must be a positive integer.")

    numerator, denominator = time_signature
    beat_seconds = 60 / bpm * (4 / denominator)
    beat_count = numerator * bars
    duration_seconds = beat_count * beat_seconds
    frame_count = validate_duration(duration_seconds, sample_rate)
    if patterns is None:
        patterns = {
            "kick": list(range(0, beat_count, numerator)),
            "snare": [
                beat
                for beat in range(beat_count)
                if beat % numerator in (1, 3) and numerator >= 4
            ],
            "hihat": list(range(beat_count)),
        }
    defaults = {"kick": 0.9, "snare": 0.75, "hihat": 0.35}
    if layer_amplitudes is not None:
        defaults.update(layer_amplitudes)
    for name in ("kick", "snare", "hihat"):
        validate_amplitude(defaults[name], name=f"{name} amplitude")

    event_generators = {
        "kick": generate_kick,
        "snare": generate_snare,
        "hihat": generate_hihat,
    }
    mix = np.zeros(frame_count, dtype=np.float64)
    events: list[dict[str, float | str | int]] = []
    rng = np.random.default_rng(seed)
    for name, beats in patterns.items():
        if name not in event_generators:
            raise ValueError(f"Unsupported percussion layer: {name}")
        for beat in beats:
            if (
                isinstance(beat, bool)
                or not isinstance(beat, int)
                or not 0 <= beat < beat_count
            ):
                raise ValueError(f"{name} event beat {beat!r} is outside the rhythm.")
            onset = int(round(beat * beat_seconds * sample_rate))
            event = event_generators[name](
                sample_rate=sample_rate,
                amplitude=defaults[name],
                seed=int(rng.integers(0, 2**32)),
            )
            end = min(frame_count, onset + event.samples.shape[0])
            mix[onset:end] += event.samples[: end - onset, 0]
            events.append(
                {"instrument": name, "beat": beat, "onset_seconds": beat * beat_seconds}
            )

    events.sort(key=lambda event: float(event["onset_seconds"]))
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    limiter_gain = 1.0 if peak <= 1 else 1 / peak
    mix *= limiter_gain
    return make_audio(
        mix,
        sample_rate=sample_rate,
        metadata={
            "generator": "rhythm",
            "parameters": {
                "bpm": bpm,
                "time_signature": list(time_signature),
                "bars": bars,
                "sample_rate": sample_rate,
                "patterns": patterns,
                "layer_amplitudes": defaults,
                "seed": seed,
            },
            "events": events,
            "limiter_gain": limiter_gain,
        },
    )
