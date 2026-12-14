"""Deterministic mathematical audio generators."""

from wavesearch.synth.generators.adversarial import (
    AdversarialPair,
    evaluate_wavelet_collision_candidate,
    generate_harmonic_similarity_pair,
    generate_localized_difference_pair,
    generate_phase_variation_pair,
    generate_temporal_structure_pair,
    generate_wavelet_collision_candidates,
)
from wavesearch.synth.generators.composite import generate_composition
from wavesearch.synth.generators.musical import (
    INSTRUMENT_PRESETS,
    generate_arpeggio,
    generate_chord,
    generate_harmonic_tone,
    generate_instrument_note,
    generate_note,
    generate_scale,
    note_to_frequency,
)
from wavesearch.synth.generators.noise import (
    generate_brown_noise,
    generate_noise,
    generate_pink_noise,
    generate_white_noise,
)
from wavesearch.synth.generators.oscillators import (
    generate_sawtooth,
    generate_sine,
    generate_square,
    generate_triangle,
)
from wavesearch.synth.generators.percussion import (
    generate_hihat,
    generate_kick,
    generate_rhythm,
    generate_snare,
)
from wavesearch.synth.generators.sweeps import (
    generate_exponential_sweep,
    generate_linear_sweep,
    generate_logarithmic_sweep,
)

__all__ = [
    "AdversarialPair",
    "INSTRUMENT_PRESETS",
    "generate_brown_noise",
    "generate_arpeggio",
    "generate_chord",
    "generate_composition",
    "generate_exponential_sweep",
    "generate_harmonic_similarity_pair",
    "generate_harmonic_tone",
    "generate_hihat",
    "generate_instrument_note",
    "generate_kick",
    "generate_linear_sweep",
    "generate_logarithmic_sweep",
    "generate_localized_difference_pair",
    "generate_note",
    "generate_phase_variation_pair",
    "generate_noise",
    "generate_pink_noise",
    "generate_rhythm",
    "generate_sawtooth",
    "generate_scale",
    "generate_sine",
    "generate_snare",
    "generate_square",
    "generate_temporal_structure_pair",
    "generate_triangle",
    "generate_white_noise",
    "generate_wavelet_collision_candidates",
    "evaluate_wavelet_collision_candidate",
    "note_to_frequency",
]
