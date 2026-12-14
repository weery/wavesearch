"""Generate representative oscillator, noise, and sweep WAV files."""

from pathlib import Path

from wavesearch.synth import (
    generate_brown_noise,
    generate_linear_sweep,
    generate_pink_noise,
    generate_sawtooth,
    generate_sine,
    generate_square,
    generate_triangle,
    generate_white_noise,
    save_wav,
)


def main() -> None:
    output = Path("datasets/generated/basic")
    signals = {
        "sine_440": generate_sine(440, 2, seed=42),
        "square_220": generate_square(220, 2, seed=42),
        "triangle_330": generate_triangle(330, 2, seed=42),
        "sawtooth_110": generate_sawtooth(110, 2, seed=42),
        "white_noise": generate_white_noise(2, seed=42),
        "pink_noise": generate_pink_noise(2, seed=42),
        "brown_noise": generate_brown_noise(2, seed=42),
        "linear_sweep": generate_linear_sweep(40, 4_000, 2, seed=42),
    }
    for name, audio in signals.items():
        print(save_wav(audio, output / f"{name}.wav"))


if __name__ == "__main__":
    main()
