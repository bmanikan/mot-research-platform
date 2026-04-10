"""AssociationStrategy abstract base class."""

from __future__ import annotations

from abc import ABC, abstractmethod


class AssociationStrategy(ABC):
    """Abstract base class for association strategies."""

    @abstractmethod
    def associate(self, tracker, dets, frame_id) -> None:
        """Run the full association pipeline: predict, match, update tracks."""
        ...
