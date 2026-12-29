"""Canonical implementation of certified decentralized optimization."""

from .gossip import (
    CommunicationStats,
    EnvelopeCertificate,
    GossipController,
    MomentGossipState,
    local_moment_contributions,
)
from .objectives import OBJECTIVES, ObjectiveSpec
from .projection import feasible_prox, project_bounded_simplex
from .solver import Tier1Config, Tier1Solver

__all__ = [
    "OBJECTIVES",
    "CommunicationStats",
    "EnvelopeCertificate",
    "GossipController",
    "MomentGossipState",
    "ObjectiveSpec",
    "Tier1Config",
    "Tier1Solver",
    "feasible_prox",
    "local_moment_contributions",
    "project_bounded_simplex",
]
