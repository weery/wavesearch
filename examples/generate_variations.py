"""Create transformed variants of a deterministic source signal."""

from pathlib import Path

from wavesearch.synth import (
    add_noise_at_snr,
    fade_in,
    fade_out,
    generate_sine,
    high_pass_filter,
    pitch_shift,
    save_wav,
    time_stretch,
)


def main() -> None:
    output = Path("datasets/generated/variations")
    source = generate_sine(440, 3, amplitude=0.5, seed=42)
    variants = {
        "source": source,
        "noise_20db": add_noise_at_snr(source, 20, seed=7),
        "pitch_up": pitch_shift(source, 3),
        "time_stretched": time_stretch(source, 1.25),
        "high_pass": high_pass_filter(source, 200),
        "fade_in": fade_in(source, 0.5),
        "fade_out": fade_out(source, 0.5),
    }
    for name, audio in variants.items():
        print(save_wav(audio, output / f"{name}.wav"))


if __name__ == "__main__":
    main()
