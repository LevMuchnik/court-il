"""court-il: Researcher-friendly access to Israeli Supreme Court documents."""

from __future__ import annotations

from court_il.dataset import CourtDataset
from court_il.entities import Entity

__version__ = "0.1.0"


def load(path=None, **kwargs) -> CourtDataset:
    """Convenience alias for CourtDataset.load()."""
    return CourtDataset.load(path, **kwargs)


__all__ = ["CourtDataset", "Entity", "load", "__version__"]
