"""Versioned JSON manifest serialization."""

import json
from pathlib import Path
from typing import Any


def save_manifest(manifest: dict[str, Any], path: str | Path) -> Path:
    """Write a JSON manifest without silently coercing unsupported values."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(manifest, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")
    return target


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load a manifest and validate its top-level schema version."""
    with Path(path).open(encoding="utf-8") as file:
        manifest = json.load(file)
    if not isinstance(manifest, dict) or not isinstance(
        manifest.get("schema_version"), int
    ):
        raise ValueError("Manifest must be an object with an integer schema_version.")
    return manifest
