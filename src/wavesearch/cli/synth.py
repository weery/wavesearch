"""Synthetic audio CLI subcommands."""

from pathlib import Path

import typer

from wavesearch.synth import (
    DatasetBuilder,
    add_noise,
    add_noise_at_snr,
    adjust_dynamic_range,
    band_pass_filter,
    change_playback_rate,
    crop,
    fade_in,
    fade_out,
    gain,
    generate_arpeggio,
    generate_chord,
    generate_composition,
    generate_harmonic_similarity_pair,
    generate_harmonic_tone,
    generate_hihat,
    generate_instrument_note,
    generate_kick,
    generate_linear_sweep,
    generate_localized_difference_pair,
    generate_logarithmic_sweep,
    generate_noise,
    generate_note,
    generate_phase_variation_pair,
    generate_rhythm,
    generate_sawtooth,
    generate_scale,
    generate_sine,
    generate_snare,
    generate_square,
    generate_temporal_structure_pair,
    generate_triangle,
    generate_wavelet_collision_candidates,
    high_pass_filter,
    low_pass_filter,
    normalize,
    notch_filter,
    note_to_frequency,
    pad,
    pitch_shift,
    read_wav,
    resample_audio,
    save_manifest,
    save_wav,
    time_stretch,
)
from wavesearch.synth.generators.noise import NoiseKind

synth_app = typer.Typer(help="Generate and transform synthetic audio.")


def _noise_kind(value: str) -> NoiseKind:
    kinds: dict[str, NoiseKind] = {
        "white": "white",
        "pink": "pink",
        "brown": "brown",
    }
    try:
        return kinds[value.lower()]
    except KeyError as error:
        raise typer.BadParameter("kind must be white, pink, or brown.") from error


@synth_app.command("oscillator")
def synth_oscillator(
    output: Path,
    kind: str = typer.Option("sine", help="sine, square, triangle, or sawtooth"),
    frequency_hz: float = typer.Option(440.0, min=0.001),
    duration_seconds: float = typer.Option(1.0, min=0.001),
    amplitude: float = typer.Option(0.8, min=0.0, max=1.0),
    duty_cycle: float = typer.Option(0.5, min=0.001, max=0.999),
    phase: float = 0.0,
    sample_rate: int = typer.Option(44_100, min=1),
    seed: int = 0,
) -> None:
    """Generate a periodic oscillator waveform."""
    generators = {
        "sine": generate_sine,
        "square": generate_square,
        "triangle": generate_triangle,
        "sawtooth": generate_sawtooth,
    }
    key = kind.lower()
    if key not in generators:
        raise typer.BadParameter("kind must be sine, square, triangle, or sawtooth.")
    if key == "square":
        audio = generate_square(
            frequency_hz,
            duration_seconds,
            amplitude,
            duty_cycle,
            phase,
            sample_rate,
            seed=seed,
        )
    else:
        audio = generators[key](
            frequency_hz,
            duration_seconds,
            amplitude,
            phase,
            sample_rate,
            seed=seed,
        )
    typer.echo(save_wav(audio, output))


@synth_app.command("sine")
def synth_sine(
    output: Path,
    frequency_hz: float = typer.Option(440.0, min=0.001),
    duration_seconds: float = typer.Option(1.0, min=0.001),
    amplitude: float = typer.Option(0.8, min=0.0, max=1.0),
    sample_rate: int = typer.Option(44_100, min=1),
    seed: int = 0,
) -> None:
    """Generate a sine wave and save it as WAV."""
    audio = generate_sine(
        frequency_hz,
        duration_seconds,
        amplitude,
        sample_rate=sample_rate,
        seed=seed,
    )
    typer.echo(save_wav(audio, output))


@synth_app.command("noise")
def synth_noise(
    output: Path,
    kind: str = typer.Option("white", help="white, pink, or brown"),
    duration_seconds: float = typer.Option(1.0, min=0.001),
    amplitude: float = typer.Option(0.1, min=0.0, max=1.0),
    sample_rate: int = typer.Option(44_100, min=1),
    seed: int = 0,
) -> None:
    """Generate seeded white, pink, or brown noise."""
    audio = generate_noise(
        _noise_kind(kind),
        duration_seconds,
        amplitude,
        sample_rate=sample_rate,
        seed=seed,
    )
    typer.echo(save_wav(audio, output))


@synth_app.command("sweep")
def synth_sweep(
    output: Path,
    start_frequency_hz: float = typer.Option(40.0, min=0.001),
    end_frequency_hz: float = typer.Option(2_000.0, min=0.001),
    duration_seconds: float = typer.Option(2.0, min=0.001),
    kind: str = typer.Option("linear", help="linear or logarithmic"),
    amplitude: float = typer.Option(0.8, min=0.0, max=1.0),
    sample_rate: int = typer.Option(44_100, min=1),
) -> None:
    """Generate a linear or logarithmic frequency sweep."""
    generators = {
        "linear": generate_linear_sweep,
        "logarithmic": generate_logarithmic_sweep,
        "exponential": generate_logarithmic_sweep,
    }
    if kind.lower() not in generators:
        raise typer.BadParameter("kind must be linear, logarithmic, or exponential.")
    audio = generators[kind.lower()](
        start_frequency_hz,
        end_frequency_hz,
        duration_seconds,
        amplitude,
        sample_rate=sample_rate,
    )
    typer.echo(save_wav(audio, output))


@synth_app.command("note")
def synth_note(
    output: Path,
    note: str = typer.Option("A4", help="MIDI note name, MIDI number, or frequency"),
    duration_seconds: float = typer.Option(1.0, min=0.001),
    amplitude: float = typer.Option(0.8, min=0.0, max=1.0),
    sample_rate: int = typer.Option(44_100, min=1),
) -> None:
    """Generate an enveloped musical note."""
    parsed_note: int | float | str = note
    try:
        parsed_note = int(note)
    except ValueError:
        try:
            parsed_note = float(note)
        except ValueError:
            pass
    if isinstance(parsed_note, (int, float)):
        note_to_frequency(parsed_note)
    audio = generate_note(
        parsed_note,
        duration_seconds,
        amplitude,
        sample_rate=sample_rate,
    )
    typer.echo(save_wav(audio, output))


@synth_app.command("instrument-note")
def synth_instrument_note(
    output: Path,
    note: str = typer.Option("A4", help="MIDI note name, MIDI number, or frequency"),
    instrument: str = typer.Option("piano", help="piano, guitar, flute, or violin"),
    duration_seconds: float = typer.Option(1.0, min=0.001),
    amplitude: float = typer.Option(0.8, min=0.0, max=1.0),
    sample_rate: int = typer.Option(44_100, min=1),
) -> None:
    """Generate an instrument-like note and save it as WAV."""
    parsed_note: int | float | str = note
    try:
        parsed_note = int(note)
    except ValueError:
        try:
            parsed_note = float(note)
        except ValueError:
            pass
    audio = generate_instrument_note(
        parsed_note,
        duration_seconds,
        instrument,
        amplitude,
        sample_rate,
    )
    typer.echo(save_wav(audio, output))


@synth_app.command("scale")
def synth_scale(
    output: Path,
    root_note: str = "C4",
    scale_type: str = "major",
    octave_count: int = typer.Option(1, min=1),
    note_duration_seconds: float = typer.Option(0.25, min=0.001),
    amplitude: float = typer.Option(0.7, min=0.0, max=1.0),
    sample_rate: int = typer.Option(44_100, min=1),
) -> None:
    """Generate an ascending musical scale."""
    audio = generate_scale(
        root_note,
        scale_type,
        octave_count,
        note_duration_seconds,
        amplitude,
        sample_rate,
    )
    typer.echo(save_wav(audio, output))


@synth_app.command("chord")
def synth_chord(
    output: Path,
    root_note: str = "C4",
    chord_type: str = "major",
    duration_seconds: float = typer.Option(1.0, min=0.001),
    amplitude: float = typer.Option(0.7, min=0.0, max=1.0),
    sample_rate: int = typer.Option(44_100, min=1),
) -> None:
    """Generate a simultaneous musical chord."""
    audio = generate_chord(
        root_note,
        chord_type,
        duration_seconds,
        amplitude,
        sample_rate,
    )
    typer.echo(save_wav(audio, output))


@synth_app.command("arpeggio")
def synth_arpeggio(
    output: Path,
    root_note: str = "C4",
    chord_type: str = "major",
    direction: str = typer.Option("ascending", help="ascending or descending"),
    note_duration_seconds: float = typer.Option(0.25, min=0.001),
    sample_rate: int = typer.Option(44_100, min=1),
) -> None:
    """Generate an ascending or descending chord arpeggio."""
    audio = generate_arpeggio(
        root_note,
        chord_type,
        note_duration_seconds,
        direction,
        sample_rate=sample_rate,
    )
    typer.echo(save_wav(audio, output))


@synth_app.command("harmonic")
def synth_harmonic(
    output: Path,
    fundamental_frequency_hz: float = typer.Option(220.0, min=0.001),
    duration_seconds: float = typer.Option(1.0, min=0.001),
    amplitude: float = typer.Option(0.8, min=0.0, max=1.0),
    sample_rate: int = typer.Option(44_100, min=1),
) -> None:
    """Generate a fundamental with a decaying harmonic series."""
    audio = generate_harmonic_tone(
        fundamental_frequency_hz,
        duration_seconds,
        amplitude=amplitude,
        sample_rate=sample_rate,
    )
    typer.echo(save_wav(audio, output))


@synth_app.command("percussion")
def synth_percussion(
    output: Path,
    kind: str = typer.Option("kick", help="kick, snare, hihat, or rhythm"),
    duration_seconds: float = typer.Option(0.5, min=0.001),
    bpm: float = typer.Option(120.0, min=1.0),
    sample_rate: int = typer.Option(44_100, min=1),
    seed: int = 0,
) -> None:
    """Generate a kick, snare, hi-hat, or rhythm pattern."""
    generators = {
        "kick": lambda: generate_kick(
            duration_seconds, sample_rate=sample_rate, seed=seed
        ),
        "snare": lambda: generate_snare(
            duration_seconds, sample_rate=sample_rate, seed=seed
        ),
        "hihat": lambda: generate_hihat(
            duration_seconds, sample_rate=sample_rate, seed=seed
        ),
        "rhythm": lambda: generate_rhythm(bpm=bpm, sample_rate=sample_rate, seed=seed),
    }
    if kind.lower() not in generators:
        raise typer.BadParameter("kind must be kick, snare, hihat, or rhythm.")
    typer.echo(save_wav(generators[kind.lower()](), output))


@synth_app.command("composition")
def synth_composition(
    output: Path,
    duration_seconds: float = typer.Option(8.0, min=0.1),
    bpm: float = typer.Option(100.0, min=1.0),
    complexity: float = typer.Option(0.5, min=0.0, max=1.0),
    sample_rate: int = typer.Option(44_100, min=1),
    seed: int = 0,
) -> None:
    """Generate a seeded layered musical passage."""
    audio = generate_composition(
        duration_seconds, bpm, complexity, sample_rate=sample_rate, seed=seed
    )
    typer.echo(save_wav(audio, output))


@synth_app.command("transform")
def synth_transform(
    source: Path,
    output: Path,
    operation: str = typer.Option(
        ...,
        help=(
            "gain, normalize, compress, pitch, stretch, speed, resample, fade-in, "
            "fade-out, noise, snr, crop, pad, or filter"
        ),
    ),
    amount: float = 1.0,
    end: float = 0.0,
    kind: str = typer.Option("white", help="Noise kind or filter kind"),
    seed: int = 0,
) -> None:
    """Apply one documented transformation to an input WAV."""
    audio = read_wav(source)
    operation = operation.lower()
    if operation == "gain":
        result = gain(audio, amount)
    elif operation == "normalize":
        result = normalize(audio, amount)
    elif operation == "compress":
        result = adjust_dynamic_range(audio, amount, end)
    elif operation == "pitch":
        result = pitch_shift(audio, amount)
    elif operation == "stretch":
        result = time_stretch(audio, amount)
    elif operation == "speed":
        result = change_playback_rate(audio, amount)
    elif operation == "resample":
        result = resample_audio(audio, int(amount))
    elif operation == "fade-in":
        result = fade_in(audio, amount)
    elif operation == "fade-out":
        result = fade_out(audio, amount)
    elif operation == "noise":
        result = add_noise(audio, _noise_kind(kind), amount, seed)
    elif operation == "snr":
        result = add_noise_at_snr(audio, amount, _noise_kind(kind), seed)
    elif operation == "crop":
        result = crop(audio, amount, end)
    elif operation == "pad":
        result = pad(audio, amount, end)
    elif operation == "filter":
        filter_kind = kind.lower()
        if filter_kind not in {"low", "high", "band", "notch"}:
            raise typer.BadParameter("filter kind must be low, high, band, or notch.")
        if filter_kind == "band":
            result = band_pass_filter(audio, amount, end)
        elif filter_kind == "notch":
            result = notch_filter(audio, amount)
        elif filter_kind == "low":
            result = low_pass_filter(audio, amount)
        else:
            result = high_pass_filter(audio, amount)
    else:
        raise typer.BadParameter(f"Unsupported transformation: {operation}")
    typer.echo(save_wav(result, output))


@synth_app.command("export")
def synth_export(
    source: Path,
    output: Path,
    subtype: str = typer.Option(
        "PCM_16", help="WAV encoding: PCM_16, PCM_24, or FLOAT"
    ),
) -> None:
    """Re-export an existing WAV using a selected supported encoding."""
    encoding = subtype.upper()
    if encoding not in {"PCM_16", "PCM_24", "FLOAT"}:
        raise typer.BadParameter("subtype must be PCM_16, PCM_24, or FLOAT.")
    typer.echo(save_wav(read_wav(source), output, encoding))


@synth_app.command("dataset")
def synth_dataset(
    output: Path,
    basic: int = typer.Option(0, min=0),
    musical: int = typer.Option(0, min=0),
    percussion: int = typer.Option(0, min=0),
    adversarial_pairs: int = typer.Option(0, min=0),
    sample_rate: int = typer.Option(44_100, min=1),
    seed: int = 0,
) -> None:
    """Build and export a reproducible dataset and its JSON manifest."""
    builder = DatasetBuilder(seed=seed, sample_rate=sample_rate)
    builder.add_basic_signals(basic)
    builder.add_musical_signals(musical)
    builder.add_percussion_signals(percussion)
    builder.add_adversarial_pairs(adversarial_pairs)
    typer.echo(builder.build().export(output))


@synth_app.command("adversarial")
def synth_adversarial(
    output: Path,
    kind: str = typer.Option(
        "phase", help="temporal, localized, phase, harmonic, or wavelet"
    ),
    duration_seconds: float = typer.Option(2.0, min=0.1),
    sample_rate: int = typer.Option(44_100, min=1),
    seed: int = 0,
) -> None:
    """Generate an adversarial pair and save both audio files and metadata."""
    generators = {
        "temporal": generate_temporal_structure_pair,
        "localized": generate_localized_difference_pair,
        "phase": generate_phase_variation_pair,
        "harmonic": generate_harmonic_similarity_pair,
    }
    output.mkdir(parents=True, exist_ok=True)
    if kind.lower() == "wavelet":
        pairs = generate_wavelet_collision_candidates(
            1, duration_seconds, sample_rate, seed
        )
        pair = pairs[0]
    elif kind.lower() in generators:
        pair = generators[kind.lower()](
            duration_seconds=duration_seconds, sample_rate=sample_rate
        )
    else:
        raise typer.BadParameter("Unsupported adversarial pair kind.")
    save_wav(pair.signal_a, output / "signal_a.wav")
    save_wav(pair.signal_b, output / "signal_b.wav")
    save_manifest(pair.to_manifest(), output / "relationship.json")
    typer.echo(output)
