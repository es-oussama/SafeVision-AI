"""Explicit local checkpoint profiles; no downloads or fallback selection."""

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from src.utils import ROOT

DEFAULT_MODE = "balanced"


@dataclass(frozen=True)
class ModelProfile:
    key: str
    filename: str
    architecture: str
    input_size: int
    path: Path
    experimental: bool = False


PROFILES = MappingProxyType({
    "fast": ModelProfile("fast", "best_v1.pt", "YOLOv8n", 416, ROOT / "models" / "best_v1.pt"),
    "balanced": ModelProfile("balanced", "best_v2.pt", "YOLOv8n", 640, ROOT / "models" / "best_v2.pt"),
    "detailed": ModelProfile("detailed", "best_v3.pt", "YOLOv8s", 640, ROOT / "models" / "best_v3.pt"),
})

# Keep the three historical protocol profiles stable. Experimental additions
# are opt-in and appear in the UI only after a complete local checkpoint exists.
EXPERIMENTAL_PROFILES = MappingProxyType({
    "experimental_v4": ModelProfile("experimental_v4", "best_v4.pt", "YOLOv8s", 640,
                                    ROOT / "models" / "best_v4.pt", experimental=True),
})


def selectable_profiles():
    """Historical modes plus installed experimental checkpoints, never downloads."""
    return {**PROFILES, **{key: profile for key, profile in EXPERIMENTAL_PROFILES.items()
                           if profile.path.is_file()}}


def get_profile(mode: str = DEFAULT_MODE) -> ModelProfile:
    try:
        return {**PROFILES, **EXPERIMENTAL_PROFILES}[mode]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Unknown detection mode {mode!r}; expected {', '.join([*PROFILES, *EXPERIMENTAL_PROFILES])}.") from exc


class FrozenDict(dict):
    """JSON-compatible immutable metadata, including nested class mappings."""

    def _immutable(self, *args, **kwargs):
        raise TypeError("Model metadata is immutable.")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _immutable

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


def freeze_metadata(value):
    if isinstance(value, dict):
        return FrozenDict({key: freeze_metadata(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze_metadata(item) for item in value)
    return value


def model_snapshot(detector):
    """Freeze a producing detector's metadata; tolerate pipeline test doubles."""
    metadata = getattr(detector, "metadata", None)
    return freeze_metadata(dict(metadata)) if metadata is not None else None
