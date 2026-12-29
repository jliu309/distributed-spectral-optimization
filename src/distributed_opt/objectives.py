"""Objective definitions and structural moment sets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ObjectiveSpec:
    """Polynomial spectral objective ``J(v) = v.T @ C @ v``."""

    name: str
    C: np.ndarray

    def __post_init__(self) -> None:
        C = np.asarray(self.C, dtype=float)
        if C.ndim != 2 or C.shape[0] != C.shape[1]:
            raise ValueError("C must be square")
        object.__setattr__(self, "C", C.copy())

    @property
    def degree(self) -> int:
        return self.C.shape[0] - 1

    @property
    def symmetric_coupling(self) -> np.ndarray:
        return self.C + self.C.T

    @property
    def active_rows(self) -> tuple[int, ...]:
        """High-moment Delta rows that enter the sequential model."""
        S = self.symmetric_coupling
        return tuple(
            row for row in range(2, self.degree + 1) if np.any(np.abs(S[row, :]) > 0.0)
        )

    @property
    def gossip_rows(self) -> tuple[int, ...]:
        """Unknown aggregates coupled to another nonconstant moment."""
        S = self.symmetric_coupling
        return tuple(
            row for row in range(2, self.degree + 1) if np.any(np.abs(S[row, 2:]) > 0.0)
        )

    def assemble_estimate(
        self,
        n: int,
        twice_weight_budget: float,
        gossip_estimate: np.ndarray,
    ) -> np.ndarray:
        estimate = np.zeros(self.degree + 1, dtype=float)
        estimate[0] = float(n)
        if self.degree >= 1:
            estimate[1] = float(twice_weight_budget)
        values = np.asarray(gossip_estimate, dtype=float)
        if values.shape != (len(self.gossip_rows),):
            raise ValueError("gossip estimate has the wrong dimension")
        for offset, row in enumerate(self.gossip_rows):
            estimate[row] = values[offset]
        return estimate


C_VARIANCE = np.array(
    [
        [0.0, 0.0, 1.0],
        [0.0, -2.0, 0.0],
        [1.0, 0.0, 0.0],
    ]
)

C_DEGREE4 = np.array(
    [
        [0.0, 0.0, -1.0, 0.0, 1.0],
        [0.0, 2.0, 0.0, -4.0, 0.0],
        [-1.0, 0.0, 6.0, 0.0, 0.0],
        [0.0, -4.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0],
    ]
)

C_R1 = np.zeros((5, 5), dtype=float)
C_R1[0, 2] = -1.0
C_R1[2, 0] = -1.0
C_R1[2, 2] = 1.0

C_R2 = np.zeros((7, 7), dtype=float)
C_R2[2, 4] = 1.0
C_R2[4, 2] = 1.0
C_R2[3, 3] = -2.0

OBJECTIVES = {
    "variance": ObjectiveSpec("variance", C_VARIANCE),
    "degree4": ObjectiveSpec("degree4", C_DEGREE4),
    "R1": ObjectiveSpec("R1", C_R1),
    "R2": ObjectiveSpec("R2", C_R2),
}
