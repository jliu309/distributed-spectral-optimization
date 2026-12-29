"""Decentralized spectral-moment gossip and deterministic envelopes."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

from .graph import edge_index


def _neighbor_data(
    adjacency: np.ndarray,
) -> tuple[list[list[tuple[int, float]]], np.ndarray]:
    n = adjacency.shape[0]
    neighbors: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for node in range(n):
        for other in np.flatnonzero(adjacency[node] > 0.0):
            neighbors[node].append((int(other), float(adjacency[node, other])))
    return neighbors, adjacency.sum(axis=1).astype(float)


def _local_closed_walk_value(
    neighbors: list[list[tuple[int, float]]],
    degrees: np.ndarray,
    source: int,
    power: int,
) -> float:
    """Compute ``(L**power)[source, source]`` from a local labeled ball."""
    if power == 0:
        return 1.0
    radius = power // 2
    distances = {source: 0}
    queue: deque[int] = deque([source])
    while queue:
        node = queue.popleft()
        if distances[node] >= radius:
            continue
        for other, _ in neighbors[node]:
            if other not in distances:
                distances[other] = distances[node] + 1
                queue.append(other)

    values = {source: 1.0}
    for step in range(1, power + 1):
        next_values: dict[int, float] = {}
        for node, value in values.items():
            next_values[node] = next_values.get(node, 0.0) + value * degrees[node]
            for other, weight in neighbors[node]:
                next_values[other] = next_values.get(other, 0.0) - value * weight
        maximum_distance = min(step, power - step)
        values = {
            node: value
            for node, value in next_values.items()
            if distances.get(node, radius + 1) <= maximum_distance
        }
    return float(values.get(source, 0.0))


def local_moment_contributions(
    adjacency: np.ndarray, rows: tuple[int, ...] | list[int]
) -> np.ndarray:
    """Return node-local diagonal contributions without forming ``L**k``."""
    adjacency = np.asarray(adjacency, dtype=float)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be square")
    if not np.allclose(adjacency, adjacency.T):
        raise ValueError("adjacency must be symmetric")
    moment_rows = tuple(int(row) for row in rows)
    neighbors, degrees = _neighbor_data(adjacency)
    contributions = np.zeros((adjacency.shape[0], len(moment_rows)), dtype=float)
    for node in range(adjacency.shape[0]):
        for offset, power in enumerate(moment_rows):
            if power < 0:
                raise ValueError("moment powers must be nonnegative")
            contributions[node, offset] = _local_closed_walk_value(
                neighbors, degrees, node, power
            )
    return contributions


@dataclass
class CommunicationStats:
    pairwise_events: int = 0
    neighbor_messages: int = 0
    scalar_transmissions: int = 0
    envelope_rounds: int = 0
    attempted_steps: int = 0
    accepted_steps: int = 0
    legacy_comm_rounds_proxy: int = 0
    worker_selection_control_counted: bool = False

    def record_pairwise(self, moment_count: int, events: int = 1) -> None:
        self.pairwise_events += events
        self.neighbor_messages += 2 * events
        self.scalar_transmissions += 2 * moment_count * events

    def record_envelope(self, edge_count: int, moment_count: int, rounds: int) -> None:
        self.envelope_rounds += rounds
        self.neighbor_messages += 2 * edge_count * rounds
        self.scalar_transmissions += 4 * moment_count * edge_count * rounds

    def record_attempt(self, accepted: bool) -> None:
        self.attempted_steps += 1
        if accepted:
            self.accepted_steps += 1

    def as_dict(self) -> dict[str, int | bool]:
        return asdict(self)


class MomentGossipState:
    """Simulator for node-owned state under randomized edge exchanges."""

    def __init__(
        self,
        edges: np.ndarray,
        states: np.ndarray,
        rows: tuple[int, ...],
        seed: int = 0,
    ) -> None:
        self.edges = np.asarray(edges, dtype=int).reshape((-1, 2))
        self._states = np.asarray(states, dtype=float).copy()
        self.rows = tuple(rows)
        if self._states.ndim != 2 or self._states.shape[1] != len(self.rows):
            raise ValueError("state dimensions do not match moment rows")
        self.n = self._states.shape[0]
        if self.n > 1 and len(self.edges) == 0:
            raise ValueError("gossip topology must be connected")
        self._validate_connected()
        self.rng = np.random.default_rng(seed)
        destinations = np.concatenate(
            (
                np.arange(self.n, dtype=int),
                self.edges[:, 0],
                self.edges[:, 1],
            )
        )
        sources = np.concatenate(
            (
                np.arange(self.n, dtype=int),
                self.edges[:, 1],
                self.edges[:, 0],
            )
        )
        order = np.argsort(destinations, kind="stable")
        destinations = destinations[order]
        self._flood_sources = sources[order]
        self._flood_offsets = np.flatnonzero(
            np.concatenate(([True], destinations[1:] != destinations[:-1]))
        )

    @classmethod
    def from_graph(
        cls, adjacency: np.ndarray, rows: tuple[int, ...], seed: int = 0
    ) -> MomentGossipState:
        return cls(
            edge_index(adjacency),
            local_moment_contributions(adjacency, rows),
            rows,
            seed,
        )

    @property
    def moment_count(self) -> int:
        return len(self.rows)

    def _validate_connected(self) -> None:
        if self.n <= 1:
            return
        neighbors: list[list[int]] = [[] for _ in range(self.n)]
        for left, right in self.edges:
            neighbors[int(left)].append(int(right))
            neighbors[int(right)].append(int(left))
        reached = {0}
        queue = deque([0])
        while queue:
            node = queue.popleft()
            for other in neighbors[node]:
                if other not in reached:
                    reached.add(other)
                    queue.append(other)
        if len(reached) != self.n:
            raise ValueError("gossip topology must be connected")

    def node_state(self, node: int) -> np.ndarray:
        return self._states[node].copy()

    def aggregate_estimate(self, node: int) -> np.ndarray:
        return self.n * self.node_state(node)

    def pairwise_event(self, stats: CommunicationStats | None = None) -> None:
        if self.moment_count == 0 or len(self.edges) == 0:
            return
        self.mix_edge(int(self.rng.integers(len(self.edges))), stats)

    def mix_edge(
        self, edge_offset: int, stats: CommunicationStats | None = None
    ) -> None:
        """Mix one explicit edge; useful for fixtures and deterministic parity."""
        if self.moment_count == 0:
            return
        left, right = self.edges[edge_offset]
        average = 0.5 * (self._states[left] + self._states[right])
        self._states[left] = average
        self._states[right] = average
        if stats is not None:
            stats.record_pairwise(self.moment_count)

    def run_events(self, count: int, stats: CommunicationStats | None = None) -> None:
        if count < 0:
            raise ValueError("event count must be nonnegative")
        if count == 0 or self.moment_count == 0 or len(self.edges) == 0:
            return
        selections = self.rng.integers(len(self.edges), size=count)
        selected_edges = self.edges[selections]

        # Endpoint dependencies preserve each node's event order. Events at
        # the same level have disjoint endpoints and therefore commute.
        last_level = np.full(self.n, -1, dtype=np.int64)
        levels = np.empty(count, dtype=np.int64)
        for position, (left, right) in enumerate(selected_edges):
            level = max(int(last_level[left]), int(last_level[right])) + 1
            levels[position] = level
            last_level[left] = level
            last_level[right] = level

        order = np.argsort(levels, kind="stable")
        ordered_selections = selections[order]
        level_ends = np.cumsum(np.bincount(levels))
        position = 0
        for end in level_ends:
            offsets = ordered_selections[position:end]
            left = self.edges[offsets, 0]
            right = self.edges[offsets, 1]
            average = 0.5 * (self._states[left] + self._states[right])
            self._states[left] = average
            self._states[right] = average
            position = int(end)
        if stats is not None:
            stats.record_pairwise(self.moment_count, count)

    def inject_delta(self, node: int, Delta: np.ndarray) -> None:
        values = np.asarray(Delta, dtype=float)
        if self.moment_count == 0:
            return
        if values.shape == (self.moment_count,):
            selected = values
        elif values.ndim == 1 and values.size > max(self.rows):
            selected = values[np.array(self.rows, dtype=int)]
        else:
            raise ValueError("Delta has the wrong dimension")
        self._states[node] += selected

    def state_sum(self, *, test_mode: bool = False) -> np.ndarray:
        if not test_mode:
            raise RuntimeError("central state sum is available only in test_mode")
        return self._states.sum(axis=0)


@dataclass(frozen=True)
class EnvelopeCertificate:
    center: int
    aggregate_estimate: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    coordinate_bounds: np.ndarray
    eps_l2: float
    relative_eps: float
    protocol_rounds: int
    computation_rounds: int
    pairwise_events_used: int
    capped: bool = False
    conditional: bool = False
    mode: str = "adaptive"
    target_eps_l2: float | None = None
    target_met: bool = True


class GossipController:
    """Pairwise gossip plus root-free min/max envelope certification."""

    def __init__(
        self,
        state: MomentGossipState,
        stats: CommunicationStats | None = None,
    ) -> None:
        self.state = state
        self.stats = stats if stats is not None else CommunicationStats()

    def _zero_certificate(
        self, center: int, mode: str, target_eps_l2: float | None = None
    ) -> EnvelopeCertificate:
        empty = np.zeros(0, dtype=float)
        return EnvelopeCertificate(
            center=center,
            aggregate_estimate=empty,
            lower=empty,
            upper=empty,
            coordinate_bounds=empty,
            eps_l2=0.0,
            relative_eps=0.0,
            protocol_rounds=0,
            computation_rounds=0,
            pairwise_events_used=0,
            mode=mode,
            target_eps_l2=target_eps_l2,
            target_met=True,
        )

    def flood_batch(
        self, centers: list[int] | tuple[int, ...], *, events_used: int = 0
    ) -> list[EnvelopeCertificate]:
        """Flood one shared envelope and materialize a certificate per center."""
        centers = [int(center) for center in centers]
        if not centers:
            return []
        if len(set(centers)) != len(centers):
            raise ValueError("batch centers must be unique")
        if any(center < 0 or center >= self.state.n for center in centers):
            raise ValueError("batch center out of range")
        if self.state.moment_count == 0:
            return [self._zero_certificate(center, "envelope") for center in centers]
        lower = self.state._states.copy()
        upper = self.state._states.copy()
        protocol_rounds = max(self.state.n - 1, 0)
        computation_rounds = 0
        for _ in range(protocol_rounds):
            old_lower = lower
            old_upper = upper
            messages_lower = old_lower[self.state._flood_sources]
            messages_upper = old_upper[self.state._flood_sources]
            lower = np.minimum.reduceat(
                messages_lower, self.state._flood_offsets, axis=0
            )
            upper = np.maximum.reduceat(
                messages_upper, self.state._flood_offsets, axis=0
            )
            computation_rounds += 1
            if np.array_equal(lower, old_lower) and np.array_equal(upper, old_upper):
                break
        self.stats.record_envelope(
            len(self.state.edges), self.state.moment_count, protocol_rounds
        )
        certificates = []
        for center in centers:
            node_state = self.state.node_state(center)
            bounds = self.state.n * np.maximum(
                node_state - lower[center], upper[center] - node_state
            )
            bounds = np.maximum(bounds, 0.0)
            estimate = self.state.n * node_state
            eps_l2 = float(np.linalg.norm(bounds))
            relative = eps_l2 / max(float(np.linalg.norm(estimate)), 1.0)
            certificates.append(
                EnvelopeCertificate(
                    center=center,
                    aggregate_estimate=estimate,
                    lower=lower[center].copy(),
                    upper=upper[center].copy(),
                    coordinate_bounds=bounds,
                    eps_l2=eps_l2,
                    relative_eps=relative,
                    protocol_rounds=protocol_rounds,
                    computation_rounds=computation_rounds,
                    pairwise_events_used=events_used,
                    mode="envelope",
                )
            )
        return certificates

    def flood(self, center: int, *, events_used: int = 0) -> EnvelopeCertificate:
        return self.flood_batch([center], events_used=events_used)[0]

    def certify_batch(
        self,
        centers: list[int] | tuple[int, ...],
        *,
        mode: Literal["adaptive", "fixed", "configured"] = "adaptive",
        target_rel_eps: float = 1e-3,
        max_events: int = 30_000,
        fixed_events: int | None = None,
        configured_eps_l2: float | None = None,
    ) -> list[EnvelopeCertificate]:
        """Certify a conflict-free batch with shared gossip and flooding."""
        centers = [int(center) for center in centers]
        if not centers:
            return []
        if self.state.moment_count == 0:
            return [self._zero_certificate(center, mode) for center in centers]
        if mode == "configured":
            if configured_eps_l2 is None or configured_eps_l2 < 0.0:
                raise ValueError("configured mode requires a nonnegative eps_l2")
            output = []
            for center in centers:
                estimate = self.state.aggregate_estimate(center)
                relative = configured_eps_l2 / max(float(np.linalg.norm(estimate)), 1.0)
                unknown = np.full(self.state.moment_count, np.nan)
                output.append(
                    EnvelopeCertificate(
                        center=center,
                        aggregate_estimate=estimate,
                        lower=unknown,
                        upper=unknown,
                        coordinate_bounds=unknown,
                        eps_l2=float(configured_eps_l2),
                        relative_eps=relative,
                        protocol_rounds=0,
                        computation_rounds=0,
                        pairwise_events_used=0,
                        conditional=True,
                        mode=mode,
                    )
                )
            return output
        if mode == "fixed":
            if fixed_events is None or fixed_events < 0:
                raise ValueError("fixed mode requires a nonnegative event count")
            self.state.run_events(fixed_events, self.stats)
            certificates = self.flood_batch(centers, events_used=fixed_events)
            return [
                EnvelopeCertificate(**{**certificate.__dict__, "mode": mode})
                for certificate in certificates
            ]
        if mode != "adaptive":
            raise ValueError(f"batch certification does not support mode: {mode}")
        if target_rel_eps < 0.0 or max_events < 0:
            raise ValueError("adaptive tolerances must be nonnegative")

        used = 0
        certificates: list[EnvelopeCertificate] | None = None
        chunk_size = max(len(self.state.edges), 1)
        while used < max_events:
            chunk = min(chunk_size, max_events - used)
            self.state.run_events(chunk, self.stats)
            used += chunk
            certificates = self.flood_batch(centers, events_used=used)
            if all(item.relative_eps <= target_rel_eps for item in certificates):
                break
        if certificates is None:
            certificates = self.flood_batch(centers, events_used=0)
        target_met = all(item.relative_eps <= target_rel_eps for item in certificates)
        capped = not target_met and used >= max_events
        return [
            EnvelopeCertificate(
                **{
                    **certificate.__dict__,
                    "capped": capped,
                    "mode": mode,
                    "target_met": target_met,
                }
            )
            for certificate in certificates
        ]

    def certify(
        self,
        center: int,
        *,
        mode: Literal["adaptive", "fixed", "configured", "scheduled"] = "adaptive",
        target_rel_eps: float = 1e-3,
        target_eps_l2: float | None = None,
        max_events: int | None = 30_000,
        fixed_events: int | None = None,
        configured_eps_l2: float | None = None,
    ) -> EnvelopeCertificate:
        if self.state.moment_count == 0:
            return self._zero_certificate(center, mode, target_eps_l2)
        if mode == "configured":
            if configured_eps_l2 is None or configured_eps_l2 < 0.0:
                raise ValueError("configured mode requires a nonnegative eps_l2")
            estimate = self.state.aggregate_estimate(center)
            relative = configured_eps_l2 / max(float(np.linalg.norm(estimate)), 1.0)
            unknown = np.full(self.state.moment_count, np.nan)
            return EnvelopeCertificate(
                center=center,
                aggregate_estimate=estimate,
                lower=unknown,
                upper=unknown,
                coordinate_bounds=unknown,
                eps_l2=float(configured_eps_l2),
                relative_eps=relative,
                protocol_rounds=0,
                computation_rounds=0,
                pairwise_events_used=0,
                conditional=True,
                mode=mode,
            )
        if mode == "fixed":
            if fixed_events is None or fixed_events < 0:
                raise ValueError("fixed mode requires a nonnegative event count")
            self.state.run_events(fixed_events, self.stats)
            certificate = self.flood(center, events_used=fixed_events)
            return EnvelopeCertificate(**{**certificate.__dict__, "mode": mode})
        if mode == "scheduled":
            if target_eps_l2 is None or target_eps_l2 < 0.0:
                raise ValueError("scheduled mode requires a nonnegative target_eps_l2")
            if max_events is not None and max_events < 0:
                raise ValueError("scheduled max_events must be nonnegative or None")

            used = 0
            certificate = self.flood(center, events_used=0)
            while certificate.eps_l2 > target_eps_l2 and (
                max_events is None or used < max_events
            ):
                chunk_size = max(len(self.state.edges), 1)
                chunk = (
                    chunk_size
                    if max_events is None
                    else min(chunk_size, max_events - used)
                )
                if chunk <= 0:
                    break
                self.state.run_events(chunk, self.stats)
                used += chunk
                certificate = self.flood(center, events_used=used)
            target_met = certificate.eps_l2 <= target_eps_l2
            capped = not target_met and max_events is not None and used >= max_events
            return EnvelopeCertificate(
                **{
                    **certificate.__dict__,
                    "capped": capped,
                    "mode": mode,
                    "target_eps_l2": float(target_eps_l2),
                    "target_met": target_met,
                }
            )
        if mode != "adaptive":
            raise ValueError(f"unknown gossip mode: {mode}")
        if max_events is None:
            raise ValueError("adaptive mode requires a finite max_events")
        if target_rel_eps < 0.0 or max_events < 0:
            raise ValueError("adaptive tolerances must be nonnegative")

        used = 0
        certificate: EnvelopeCertificate | None = None
        chunk_size = max(len(self.state.edges), 1)
        while used < max_events:
            chunk = min(chunk_size, max_events - used)
            self.state.run_events(chunk, self.stats)
            used += chunk
            certificate = self.flood(center, events_used=used)
            if certificate.relative_eps <= target_rel_eps:
                break
        if certificate is None:
            certificate = self.flood(center, events_used=0)
        capped = certificate.relative_eps > target_rel_eps and used >= max_events
        return EnvelopeCertificate(
            **{
                **certificate.__dict__,
                "capped": capped,
                "mode": mode,
                "target_met": certificate.relative_eps <= target_rel_eps,
            }
        )
