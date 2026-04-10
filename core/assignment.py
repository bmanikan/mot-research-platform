"""
AssignmentSolver ABC and concrete implementations.

LapjvSolver wraps the linear_assignment function from ucmc_legacy.py.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np
from lap import lapjv


class AssignmentSolver(ABC):
    """Abstract base class for bipartite matching."""

    @abstractmethod
    def solve(self, cost_matrix: np.ndarray, threshold: float):
        """Solve the assignment problem.

        Args:
            cost_matrix: (N, M) cost matrix
            threshold: cost limit for valid matches

        Returns:
            matches: (K, 2) array of (row, col) matches
            unmatched_a: array of unmatched row indices
            unmatched_b: array of unmatched column indices
        """
        ...


class LapjvSolver(AssignmentSolver):
    """Wraps lapjv with extend_cost and cost_limit — identical to ucmc_legacy.py."""

    def solve(self, cost_matrix: np.ndarray, threshold: float):
        if cost_matrix.size == 0:
            return (np.empty((0, 2), dtype=int),
                    tuple(range(cost_matrix.shape[0])),
                    tuple(range(cost_matrix.shape[1])))

        cost, x, y = lapjv(cost_matrix, extend_cost=True, cost_limit=threshold)

        matches = []
        for ix, mx in enumerate(x):
            if mx >= 0:
                matches.append([ix, mx])
        unmatched_a = np.where(x < 0)[0]
        unmatched_b = np.where(y < 0)[0]
        matches = np.asarray(matches)
        return matches, unmatched_a, unmatched_b
