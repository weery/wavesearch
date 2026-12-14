"""Shared configuration for synthetic audio generation."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AudioConfig:
    """Default audio format used by signal generators."""

    sample_rate: int = 44_100
    channels: int = 1
    seed: int | None = 0

    def __post_init__(self) -> None:
        if isinstance(self.sample_rate, bool) or not isinstance(self.sample_rate, int):
            raise TypeError("sample_rate must be an integer.")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        if isinstance(self.channels, bool) or not isinstance(self.channels, int):
            raise TypeError("channels must be an integer.")
        if self.channels not in (1, 2):
            raise ValueError("channels must be 1 (mono) or 2 (stereo).")
