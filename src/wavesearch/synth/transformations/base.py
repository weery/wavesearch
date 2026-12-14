"""Shared helpers for metadata-preserving transformations."""

from copy import deepcopy
from typing import Any

import numpy as np

from wavesearch.synth.models import SyntheticAudio


def transformed_audio(
    source: SyntheticAudio,
    samples: np.ndarray,
    *,
    name: str,
    parameters: dict[str, Any],
    sample_rate: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> SyntheticAudio:
    """Create transformed audio and append its provenance to metadata."""
    result_metadata = deepcopy(source.metadata)
    result_metadata["origin_signal_id"] = source.metadata.get(
        "origin_signal_id", source.signal_id
    )
    transformations = list(result_metadata.get("transformations", []))
    transformation = {"name": name, "parameters": parameters}
    if metadata:
        transformation.update(metadata)
    transformations.append(transformation)
    result_metadata["transformations"] = transformations
    return SyntheticAudio(
        samples,
        sample_rate or source.sample_rate,
        metadata=result_metadata,
    )
