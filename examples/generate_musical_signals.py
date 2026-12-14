"""Generate a collection of short musical notes, phrases, and rhythm clips."""

from pathlib import Path

from wavesearch.synth import (
    generate_arpeggio,
    generate_chord,
    generate_harmonic_tone,
    generate_instrument_note,
    generate_note,
    generate_rhythm,
    generate_scale,
    save_wav,
)


def main() -> None:
    output = Path("datasets/generated/musical")
    examples = {
        "piano_a4": generate_instrument_note("A4", 0.45, "piano", seed=42),
        "piano_c5": generate_instrument_note("C5", 0.45, "piano", seed=43),
        "guitar_e4": generate_instrument_note("E4", 0.45, "guitar", seed=44),
        "flute_c5": generate_instrument_note("C5", 0.55, "flute", seed=45),
        "violin_g4": generate_instrument_note("G4", 0.55, "violin", seed=46),
        "sine_a4": generate_note("A4", 0.4, seed=42),
        "c_major_scale_phrase": generate_scale(
            "C4", "major", note_duration_seconds=0.12, seed=42
        ),
        "g_major_arpeggio_phrase": generate_arpeggio(
            "G3", "major", note_duration_seconds=0.16, seed=43
        ),
        "a_minor_chord": generate_chord("A3", "minor", 0.6, seed=42),
        "harmonic_tone": generate_harmonic_tone(220, 0.6, seed=42),
        "rhythm_backbeat": generate_rhythm(
            110,
            bars=1,
            patterns={
                "kick": [0, 2],
                "snare": [1, 3],
                "hihat": [0, 1, 2, 3],
            },
            seed=42,
        ),
        "rhythm_four_on_floor": generate_rhythm(
            120,
            bars=1,
            patterns={
                "kick": [0, 1, 2, 3],
                "snare": [1, 3],
                "hihat": [0, 1, 2, 3],
            },
            seed=43,
        ),
        "rhythm_sparse": generate_rhythm(
            90,
            bars=1,
            patterns={"kick": [0], "snare": [2], "hihat": [1, 3]},
            seed=44,
        ),
    }
    for name, audio in examples.items():
        print(save_wav(audio, output / f"{name}.wav"))
    print(f"Generated {len(examples)} short musical clips in {output}")


if __name__ == "__main__":
    main()
