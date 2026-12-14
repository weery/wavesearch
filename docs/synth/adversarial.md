# Adversarial signal construction

Adversarial pairs are controlled test inputs, not claims that two signals are
equivalent. Each pair records construction parameters, signal IDs, expected
similarities, and expected differences.

The constructors cover reordered tone segments, a localized interval change,
phase changes on Fourier-bin tones, and harmonically aligned peaks with a
different fundamental. The wavelet-collision helper generates phase-varied
candidates only. `evaluate_wavelet_collision_candidate` requires a
caller-supplied feature extractor and reports a measured distance against a
caller-selected tolerance; it does not guarantee a collision.
