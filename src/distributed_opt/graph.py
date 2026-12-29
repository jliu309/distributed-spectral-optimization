"""Graph, local-support, and spectral-moment primitives."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

GraphFamily = Literal["rgg", "er", "ws", "ba"]


class GraphGenerationError(RuntimeError):
    """Structured failure for a fixed graph seed that must not be replaced."""

    def __init__(self, family: str, seed: int, reason: str) -> None:
        self.family = family
        self.seed = int(seed)
        self.reason = reason
        super().__init__(f"{family} graph seed {seed}: {reason}")


@dataclass(frozen=True)
class GraphSpec:
    family: GraphFamily = "rgg"
    n: int | None = None
    mean_degree: float = 8.0
    rewire_probability: float = 0.1
    max_attempts: int = 20


@dataclass(frozen=True)
class GraphInstance:
    adjacency: np.ndarray
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        adjacency = np.asarray(self.adjacency, dtype=float)
        if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
            raise ValueError("graph adjacency must be square")
        object.__setattr__(self, "adjacency", adjacency.copy())


def laplacian(adjacency: np.ndarray) -> np.ndarray:
    adjacency = np.asarray(adjacency, dtype=float)
    return np.diag(adjacency.sum(axis=1)) - adjacency


def induced_laplacian(adjacency: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    subgraph = adjacency[np.ix_(nodes, nodes)]
    return np.diag(subgraph.sum(axis=1)) - subgraph


def moments_from_laplacian(L: np.ndarray, degree: int) -> np.ndarray:
    eigenvalues = np.linalg.eigvalsh(L)
    return np.array([np.sum(eigenvalues**power) for power in range(degree + 1)])


def moments(adjacency: np.ndarray, degree: int) -> np.ndarray:
    return moments_from_laplacian(laplacian(adjacency), degree)


def edge_index(adjacency: np.ndarray) -> np.ndarray:
    rows, cols = np.where(np.triu(adjacency, 1) > 0.0)
    return np.column_stack((rows, cols)).astype(int, copy=False)


def make_connected_rgg(n: int, seed: int) -> tuple[np.ndarray, float]:
    """Draw a seeded geometric graph, expanding the radius until connected."""
    if n < 2:
        raise ValueError("RGG requires n >= 2")
    base = np.sqrt(np.log(n) / (np.pi * n))
    radius, maximum, step = 1.20 * base, 2.20 * base, 0.12 * base
    rng = np.random.default_rng(seed)
    points = rng.random((n, 2))
    distances2 = ((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=-1)
    while radius <= maximum + 1e-12:
        adjacency = (distances2 < radius**2).astype(float)
        np.fill_diagonal(adjacency, 0.0)
        components = connected_components(csr_matrix(adjacency > 0.0), directed=False)[
            0
        ]
        if components == 1:
            return adjacency, radius
        radius += step
    raise RuntimeError("random geometric graph did not connect")


def _is_connected(adjacency: np.ndarray) -> bool:
    return bool(
        connected_components(csr_matrix(adjacency > 0.0), directed=False)[0] == 1
    )


def _make_connected_er(spec: GraphSpec, seed: int) -> GraphInstance:
    if spec.n is None or spec.n < 2:
        raise ValueError("ER requires n >= 2")
    probability = min(spec.mean_degree / (spec.n - 1), 1.0)
    rng = np.random.default_rng(seed)
    for attempt in range(1, spec.max_attempts + 1):
        draws = rng.random((spec.n, spec.n))
        adjacency = np.triu(draws < probability, 1).astype(float)
        adjacency += adjacency.T
        if _is_connected(adjacency):
            return GraphInstance(
                adjacency,
                {
                    "family": "er",
                    "seed": seed,
                    "n": spec.n,
                    "probability": probability,
                    "generation_attempt": attempt,
                },
            )
    raise GraphGenerationError("er", seed, "connectivity attempts exhausted")


def _make_ws(spec: GraphSpec, seed: int) -> GraphInstance:
    if spec.n is None or spec.n < 3:
        raise ValueError("WS requires n >= 3")
    k = min(round(spec.mean_degree), spec.n - 1)
    k -= k % 2
    if k < 2:
        raise ValueError("WS requires an even neighborhood size >= 2")
    rng = np.random.default_rng(seed)
    adjacency = np.zeros((spec.n, spec.n), dtype=float)
    for left in range(spec.n):
        for offset in range(1, k // 2 + 1):
            right = (left + offset) % spec.n
            adjacency[left, right] = adjacency[right, left] = 1.0
    for left in range(spec.n):
        for offset in range(1, k // 2 + 1):
            right = (left + offset) % spec.n
            if adjacency[left, right] == 0.0 or rng.random() >= spec.rewire_probability:
                continue
            available = np.flatnonzero(
                (adjacency[left] == 0.0) & (np.arange(spec.n) != left)
            )
            if len(available) == 0:
                continue
            replacement = int(available[int(rng.integers(len(available)))])
            adjacency[left, right] = adjacency[right, left] = 0.0
            adjacency[left, replacement] = adjacency[replacement, left] = 1.0
    if not _is_connected(adjacency):
        raise GraphGenerationError("ws", seed, "generated topology is disconnected")
    return GraphInstance(
        adjacency,
        {
            "family": "ws",
            "seed": seed,
            "n": spec.n,
            "k": k,
            "rewire_probability": spec.rewire_probability,
        },
    )


def _make_ba(spec: GraphSpec, seed: int) -> GraphInstance:
    if spec.n is None or spec.n < 3:
        raise ValueError("BA requires n >= 3")
    m = min(max(round(spec.mean_degree / 2.0), 1), spec.n - 2)
    initial = m + 1
    rng = np.random.default_rng(seed)
    adjacency = np.zeros((spec.n, spec.n), dtype=float)
    adjacency[:initial, :initial] = 1.0
    np.fill_diagonal(adjacency, 0.0)
    for node in range(initial, spec.n):
        degrees = adjacency[:node, :node].sum(axis=1)
        probabilities = degrees / degrees.sum()
        targets = rng.choice(node, size=m, replace=False, p=probabilities)
        adjacency[node, targets] = 1.0
        adjacency[targets, node] = 1.0
    return GraphInstance(
        adjacency,
        {"family": "ba", "seed": seed, "n": spec.n, "m": m},
    )


def make_graph(spec: GraphSpec, seed: int = 0) -> GraphInstance:
    """Create one deterministic graph without substituting a failed seed."""
    if spec.family == "rgg":
        if spec.n is None:
            raise ValueError("RGG requires n")
        try:
            adjacency, radius = make_connected_rgg(spec.n, seed)
        except RuntimeError as error:
            raise GraphGenerationError("rgg", seed, str(error)) from error
        return GraphInstance(
            adjacency,
            {"family": "rgg", "seed": seed, "n": spec.n, "radius": radius},
        )
    if spec.family == "er":
        return _make_connected_er(spec, seed)
    if spec.family == "ws":
        return _make_ws(spec, seed)
    if spec.family == "ba":
        return _make_ba(spec, seed)
    raise ValueError(f"unknown graph family: {spec.family}")


def initialize_weights(
    adjacency: np.ndarray,
    initialization: Literal["uniform", "pinned_stress"] = "uniform",
    *,
    seed: int = 0,
    weight_floor: float = 0.1,
    pinned_fraction: float = 0.25,
) -> tuple[np.ndarray, dict[str, object]]:
    """Apply a paired deterministic initialization at fixed total budget."""
    graph = (np.asarray(adjacency) > 0.0).astype(float)
    if initialization == "uniform":
        return graph, {"initialization": initialization, "pinned_edges": 0}
    if initialization != "pinned_stress":
        raise ValueError(f"unknown initialization: {initialization}")
    edges = edge_index(graph)
    if len(edges) < 2:
        raise ValueError("pinned stress requires at least two edges")
    pinned_count = max(1, round(pinned_fraction * len(edges)))
    pinned_count = min(pinned_count, len(edges) - 1)
    rng = np.random.default_rng(seed)
    pinned = np.sort(rng.choice(len(edges), size=pinned_count, replace=False))
    free_weight = (len(edges) - pinned_count * weight_floor) / (
        len(edges) - pinned_count
    )
    weights = np.full(len(edges), free_weight, dtype=float)
    weights[pinned] = weight_floor
    updated = np.zeros_like(graph)
    updated[edges[:, 0], edges[:, 1]] = weights
    updated[edges[:, 1], edges[:, 0]] = weights
    return updated, {
        "initialization": initialization,
        "pinned_edges": pinned_count,
        "pinned_fraction_realized": pinned_count / len(edges),
        "free_weight": free_weight,
        "weight_budget": float(weights.sum()),
    }


def khop_support(
    adjacency: np.ndarray, seed_nodes: Iterable[int], hops: int
) -> np.ndarray:
    seeds = list(seed_nodes)
    binary = csr_matrix((adjacency > 0.0).astype(float))
    distances = shortest_path(binary, unweighted=True, indices=seeds)
    if distances.ndim == 1:
        distances = distances[None, :]
    minimum = np.min(distances, axis=0)
    return np.flatnonzero(minimum <= hops).astype(int)


def core_and_support(
    adjacency: np.ndarray, center: int, degree: int
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    neighbors = np.flatnonzero(adjacency[center] > 0.0)
    core = np.array(sorted({int(center), *(int(x) for x in neighbors)}))
    support = khop_support(adjacency, core, degree)
    subgraph = adjacency[np.ix_(core, core)]
    rows, cols = np.where(np.triu(subgraph, 1) > 0.0)
    edges = [(int(core[row]), int(core[col])) for row, col in zip(rows, cols)]
    return core, support, edges


def local_moment_jacobian(
    adjacency: np.ndarray,
    support: np.ndarray,
    edges: list[tuple[int, int]],
    degree: int,
) -> np.ndarray:
    L = induced_laplacian(adjacency, support)
    count = len(support)
    local_index = {global_node: local for local, global_node in enumerate(support)}
    powers = [np.eye(count)]
    for _ in range(1, degree):
        powers.append(powers[-1] @ L)
    jacobian = np.zeros((len(edges), degree), dtype=float)
    for edge_offset, (left, right) in enumerate(edges):
        u, v = local_index[left], local_index[right]
        for power in range(1, degree + 1):
            matrix = powers[power - 1]
            jacobian[edge_offset, power - 1] = power * (
                matrix[u, u] + matrix[v, v] - matrix[u, v] - matrix[v, u]
            )
    return jacobian


def apply_delta(
    adjacency: np.ndarray,
    edges: list[tuple[int, int]],
    delta: np.ndarray,
) -> np.ndarray:
    updated = adjacency.copy()
    for (left, right), change in zip(edges, delta):
        updated[left, right] += change
        updated[right, left] += change
    return updated


def apply_edge_weights(
    adjacency: np.ndarray,
    edges: list[tuple[int, int]],
    edge_weights: np.ndarray,
) -> np.ndarray:
    """Assign authoritative candidate weights to unique undirected edges."""
    weights = np.asarray(edge_weights, dtype=float)
    if weights.shape != (len(edges),):
        raise ValueError("edge_weights has the wrong dimension")
    if not np.all(np.isfinite(weights)):
        raise ValueError("edge_weights must be finite")
    normalized = [tuple(sorted((int(left), int(right)))) for left, right in edges]
    if any(left == right for left, right in normalized):
        raise ValueError("candidate edges must not contain self-loops")
    if len(set(normalized)) != len(normalized):
        raise ValueError("candidate edges must be unique")
    updated = np.asarray(adjacency, dtype=float).copy()
    for (left, right), weight in zip(edges, weights):
        updated[int(left), int(right)] = float(weight)
        updated[int(right), int(left)] = float(weight)
    return updated


def moment_change(
    before: np.ndarray,
    after: np.ndarray,
    support: np.ndarray,
    degree: int,
    *,
    before_moments: np.ndarray | None = None,
) -> np.ndarray:
    old = (
        moments_from_laplacian(induced_laplacian(before, support), degree)
        if before_moments is None
        else np.asarray(before_moments, dtype=float)
    )
    if old.shape != (degree + 1,):
        raise ValueError("before_moments has the wrong dimension")
    new = moments_from_laplacian(induced_laplacian(after, support), degree)
    change = new - old
    change[0] = 0.0
    change[1] = 0.0
    return change


def stable_local_moment_change(
    before: np.ndarray,
    after: np.ndarray,
    support: np.ndarray,
    degree: int,
    *,
    before_laplacian: np.ndarray | None = None,
    budget_preserving: bool = False,
) -> np.ndarray:
    """Compute local trace-power changes without subtracting large moments.

    For ``L1 = L0 + D``, the recurrence tracks
    ``E_k = L1**k - L0**k`` directly. The zeroth trace is invariant because
    the support is fixed. The first trace is forced to zero only when the
    caller has established that the candidate preserves its edge budget.
    """
    old_laplacian = (
        induced_laplacian(before, support)
        if before_laplacian is None
        else np.asarray(before_laplacian, dtype=float)
    )
    if old_laplacian.shape != (len(support), len(support)):
        raise ValueError("before_laplacian has the wrong shape")
    new_laplacian = induced_laplacian(after, support)
    laplacian_delta = new_laplacian - old_laplacian
    old_power = np.eye(len(support))
    power_delta = np.zeros_like(old_laplacian)
    change = np.zeros(degree + 1, dtype=float)
    for power in range(1, degree + 1):
        power_delta = (
            power_delta @ old_laplacian + (old_power + power_delta) @ laplacian_delta
        )
        old_power = old_power @ old_laplacian
        change[power] = float(np.trace(power_delta))
    change[0] = 0.0
    if budget_preserving and degree >= 1:
        change[1] = 0.0
    return change


def stable_local_moment_change_from_edge_delta(
    before: np.ndarray,
    support: np.ndarray,
    edges: list[tuple[int, int]],
    edge_delta: np.ndarray,
    degree: int,
    *,
    before_laplacian: np.ndarray | None = None,
    budget_preserving: bool = False,
) -> np.ndarray:
    """Track local trace-power changes from the applied edge displacement.

    This avoids both cancellation stages in ``after - before``. The edge
    displacement is derived from the same authoritative candidate weights that
    are assigned to the solver graph, so certification and commit share one
    source.
    """
    nodes = np.asarray(support, dtype=int)
    delta = np.asarray(edge_delta, dtype=float)
    if delta.shape != (len(edges),):
        raise ValueError("edge_delta has the wrong dimension")
    if not np.all(np.isfinite(delta)):
        raise ValueError("edge_delta must be finite")
    normalized_edges = [tuple(sorted((int(left), int(right)))) for left, right in edges]
    if any(left == right for left, right in normalized_edges):
        raise ValueError("moment-change edges must not contain self-loops")
    if len(set(normalized_edges)) != len(normalized_edges):
        raise ValueError("moment-change edges must be unique")
    old_laplacian = (
        induced_laplacian(before, nodes)
        if before_laplacian is None
        else np.asarray(before_laplacian, dtype=float)
    )
    if old_laplacian.shape != (len(nodes), len(nodes)):
        raise ValueError("before_laplacian has the wrong shape")
    if budget_preserving:
        residual = abs(math.fsum(float(value) for value in delta))
        scale = max(
            math.fsum(abs(float(value)) for value in delta),
            np.finfo(float).tiny,
        )
        tolerance = 64.0 * np.finfo(float).eps * scale
        if residual > tolerance:
            raise ValueError("budget-preserving edge_delta has a scaled sum residual")

    local_index = {int(node): index for index, node in enumerate(nodes)}
    diagonal_terms: list[list[float]] = [[] for _ in nodes]
    laplacian_delta = np.zeros_like(old_laplacian)
    for (left, right), value in zip(normalized_edges, delta):
        if int(left) not in local_index or int(right) not in local_index:
            raise ValueError("edge endpoint lies outside support")
        u, v = local_index[int(left)], local_index[int(right)]
        change = float(value)
        diagonal_terms[u].append(change)
        diagonal_terms[v].append(change)
        laplacian_delta[u, v] -= change
        laplacian_delta[v, u] -= change
    for index, terms in enumerate(diagonal_terms):
        laplacian_delta[index, index] = math.fsum(terms)

    old_power = np.eye(len(nodes))
    power_delta = np.zeros_like(old_laplacian)
    change = np.zeros(degree + 1, dtype=float)
    for power in range(1, degree + 1):
        power_delta = (
            power_delta @ old_laplacian + (old_power + power_delta) @ laplacian_delta
        )
        old_power = old_power @ old_laplacian
        change[power] = float(np.trace(power_delta))
    change[0] = 0.0
    if budget_preserving and degree >= 1:
        change[1] = 0.0
    return change


def project_budget(vector: np.ndarray) -> np.ndarray:
    return vector - np.mean(vector)


def model_value(Delta: np.ndarray, estimate: np.ndarray, C: np.ndarray) -> float:
    return float(Delta @ (C + C.T) @ estimate + Delta @ C @ Delta)
