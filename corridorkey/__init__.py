"""CorridorKey v2 runtime package.

The model (and therefore torch) is imported lazily, so torch-free modules such
as `corridorkey.estimates` can be imported without loading torch.
"""

__all__ = ["CorridorKeyV2"]

_CorridorKeyV2 = None


def __getattr__(name):
    global _CorridorKeyV2
    if name == "CorridorKeyV2":
        if _CorridorKeyV2 is None:
            from .model import CorridorKeyV3

            class CorridorKeyV2(CorridorKeyV3):
                """Public CorridorKey v2 runtime alias for the exported model."""

            CorridorKeyV2.__module__ = __name__
            _CorridorKeyV2 = CorridorKeyV2
        return _CorridorKeyV2
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
