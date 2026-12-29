from __future__ import annotations

import numpy as np
import pytest

from distributed_opt.gossip import (
    CommunicationStats,
    GossipController,
    MomentGossipState,
    local_moment_contributions,
)
from distributed_opt.graph import laplacian
from distributed_opt.objectives import OBJECTIVES


def path_graph(weights: tuple[float, ...]) -> np.ndarray:
    n = len(weights) + 1
    adjacency = np.zeros((n, n), dtype=float)
    for node, weight in enumerate(weights):
        adjacency[node, node + 1] = weight
        adjacency[node + 1, node] = weight
    return adjacency


def assert_literal_event_parity(
    edges: np.ndarray,
    states: np.ndarray,
    rows: tuple[int, ...],
    *,
    seed: int,
    count: int,
) -> None:
    optimized = MomentGossipState(edges, states, rows, seed=seed)
    literal = MomentGossipState(edges, states, rows, seed=seed)
    optimized_stats = CommunicationStats()
    literal_stats = CommunicationStats()

    selections = literal.rng.integers(len(literal.edges), size=count)
    for edge_offset in selections:
        literal.mix_edge(int(edge_offset), literal_stats)
    optimized.run_events(count, optimized_stats)

    for node in range(len(states)):
        assert np.array_equal(optimized.node_state(node), literal.node_state(node))
    assert optimized_stats.as_dict() == literal_stats.as_dict()
    assert optimized.rng.integers(2**63) == literal.rng.integers(2**63)


@pytest.mark.parametrize("power", [2, 3, 4, 5, 6])
def test_local_contributions_sum_to_trace(power: int) -> None:
    adjacency = path_graph((0.7, 1.4, 0.9, 1.2, 0.6))
    contributions = local_moment_contributions(adjacency, (power,))
    truth = np.trace(np.linalg.matrix_power(laplacian(adjacency), power))
    assert np.isclose(contributions[:, 0].sum(), truth, rtol=2e-13, atol=2e-13)


def test_r_zero_is_not_global_trace_on_nonuniform_graph() -> None:
    adjacency = path_graph((0.5, 1.0, 2.0))
    state = MomentGossipState.from_graph(adjacency, (2,), seed=4)
    truth = np.trace(np.linalg.matrix_power(laplacian(adjacency), 2))
    estimates = np.array([state.aggregate_estimate(i)[0] for i in range(4)])
    assert np.any(np.abs(estimates - truth) > 1e-8)


def test_pairwise_sum_preservation_and_local_delta_injection() -> None:
    adjacency = path_graph((0.5, 1.0, 2.0))
    state = MomentGossipState.from_graph(adjacency, (2, 3), seed=8)
    before = state.state_sum(test_mode=True)
    state.run_events(50)
    assert np.allclose(state.state_sum(test_mode=True), before)
    Delta = np.array([0.0, 0.0, 1.25, -0.75])
    state.inject_delta(2, Delta)
    assert np.allclose(state.state_sum(test_mode=True), before + Delta[[2, 3]])


def test_batched_events_match_literal_pairwise_sequence() -> None:
    adjacency = path_graph((0.5, 1.0, 2.0, 0.8))
    fixture = MomentGossipState.from_graph(adjacency, (2, 3), seed=0)
    fixture_states = np.vstack(
        [fixture.node_state(node) for node in range(len(adjacency))]
    )
    assert_literal_event_parity(
        fixture.edges,
        fixture_states,
        fixture.rows,
        seed=912,
        count=250,
    )


@pytest.mark.parametrize(
    ("edges", "states", "count"),
    [
        (
            np.array([[0, 1]], dtype=int),
            np.arange(6, dtype=float).reshape(2, 3),
            97,
        ),
        (
            np.array([[0, node] for node in range(1, 9)], dtype=int),
            np.arange(27, dtype=float).reshape(9, 3),
            401,
        ),
        (
            np.array([[0, 1], [1, 2], [2, 3]], dtype=int),
            np.arange(12, dtype=float).reshape(4, 3),
            311,
        ),
    ],
    ids=("repeated-edge", "star", "adjacent-edges"),
)
def test_dependency_level_adversarial_parity(
    edges: np.ndarray, states: np.ndarray, count: int
) -> None:
    assert_literal_event_parity(edges, states, (2, 3, 4), seed=417, count=count)


def test_dependency_level_random_multiseed_parity() -> None:
    rng = np.random.default_rng(20260823)
    n = 23
    edge_set = {(node, node + 1) for node in range(n - 1)}
    for _ in range(4 * n):
        left, right = sorted(rng.choice(n, size=2, replace=False))
        edge_set.add((int(left), int(right)))
    edges = np.asarray(sorted(edge_set), dtype=int)
    states = rng.normal(size=(n, 3))
    for seed in (0, 1, 19, 912, 65537):
        assert_literal_event_parity(edges, states, (2, 3, 4), seed=seed, count=2_000)


@pytest.mark.parametrize(
    ("rows", "states", "count"),
    [
        ((2,), np.arange(3, dtype=float).reshape(3, 1), 0),
        ((), np.empty((3, 0), dtype=float), 17),
    ],
    ids=("zero-events", "zero-moments"),
)
def test_run_events_noop_preserves_state_rng_and_stats(
    rows: tuple[int, ...], states: np.ndarray, count: int
) -> None:
    edges = np.array([[0, 1], [1, 2]], dtype=int)
    state = MomentGossipState(edges, states, rows, seed=88)
    control = MomentGossipState(edges, states, rows, seed=88)
    stats = CommunicationStats()

    state.run_events(count, stats)

    for node in range(len(states)):
        assert np.array_equal(state.node_state(node), control.node_state(node))
    assert stats.as_dict() == CommunicationStats().as_dict()
    assert state.rng.integers(2**63) == control.rng.integers(2**63)


def test_flooding_envelope_covers_true_aggregate_error() -> None:
    adjacency = path_graph((0.5, 1.0, 2.0, 0.8))
    state = MomentGossipState.from_graph(adjacency, (2, 3, 4), seed=19)
    state.run_events(7)
    truth = state.state_sum(test_mode=True)
    certificate = GossipController(state).flood(center=1)
    error = np.abs(certificate.aggregate_estimate - truth)
    assert certificate.protocol_rounds == adjacency.shape[0] - 1
    assert np.all(error <= certificate.coordinate_bounds + 1e-12)
    assert certificate.eps_l2 == pytest.approx(
        np.linalg.norm(certificate.coordinate_bounds)
    )


def test_communication_accounting_per_event_and_envelope_round() -> None:
    adjacency = path_graph((1.0, 2.0))
    stats = CommunicationStats()
    state = MomentGossipState.from_graph(adjacency, (2, 3), seed=1)
    controller = GossipController(state, stats)
    certificate = controller.certify(0, mode="fixed", fixed_events=3)
    assert certificate.protocol_rounds == 2
    assert stats.pairwise_events == 3
    assert stats.neighbor_messages == 6 + 2 * 2 * 2
    assert stats.scalar_transmissions == 3 * 2 * 2 + 4 * 2 * 2 * 2
    assert stats.envelope_rounds == 2


def test_adaptive_is_repeatable_and_cap_keeps_valid_envelope() -> None:
    adjacency = path_graph((0.5, 1.0, 2.0, 0.8))
    outputs = []
    for _ in range(2):
        state = MomentGossipState.from_graph(adjacency, (2, 3), seed=112)
        controller = GossipController(state)
        outputs.append(
            controller.certify(2, mode="adaptive", target_rel_eps=0.0, max_events=9)
        )
    first, second = outputs
    assert first.capped and second.capped
    assert np.array_equal(first.aggregate_estimate, second.aggregate_estimate)
    assert np.array_equal(first.coordinate_bounds, second.coordinate_bounds)
    truth = MomentGossipState.from_graph(adjacency, (2, 3), seed=112).state_sum(
        test_mode=True
    )
    assert np.linalg.norm(first.aggregate_estimate - truth) <= first.eps_l2 + 1e-12


def test_scheduled_mode_uses_absolute_l2_target_and_is_repeatable() -> None:
    adjacency = path_graph((0.5, 1.0, 2.0, 0.8))
    outputs = []
    for _ in range(2):
        state = MomentGossipState.from_graph(adjacency, (2, 3), seed=417)
        controller = GossipController(state)
        outputs.append(
            controller.certify(
                2,
                mode="scheduled",
                target_eps_l2=1e-5,
                max_events=None,
            )
        )
    first, second = outputs
    assert first.target_met and second.target_met
    assert first.target_eps_l2 == 1e-5
    assert first.eps_l2 <= 1e-5
    assert first.relative_eps != pytest.approx(first.target_eps_l2)
    assert first.pairwise_events_used == second.pairwise_events_used
    assert np.array_equal(first.aggregate_estimate, second.aggregate_estimate)


def test_scheduled_chunk_communication_accounting() -> None:
    adjacency = path_graph((1.0, 2.0))
    stats = CommunicationStats()
    state = MomentGossipState.from_graph(adjacency, (2, 3), seed=12)
    certificate = GossipController(state, stats).certify(
        0,
        mode="scheduled",
        target_eps_l2=0.0,
        max_events=2,
    )
    assert certificate.capped and not certificate.target_met
    assert stats.pairwise_events == 2
    # Initial envelope, two pairwise events, then one more envelope.
    assert stats.neighbor_messages == 2 * 2 * 2 + 2 * 2 + 2 * 2 * 2
    assert stats.scalar_transmissions == 4 * 2 * 2 * 2 + 2 * 2 * 2 + 4 * 2 * 2 * 2
    assert stats.envelope_rounds == 4


def test_configured_mode_is_explicitly_conditional() -> None:
    adjacency = path_graph((1.0, 1.5))
    state = MomentGossipState.from_graph(adjacency, (2,), seed=0)
    certificate = GossipController(state).certify(
        1, mode="configured", configured_eps_l2=2.5
    )
    assert certificate.conditional
    assert certificate.eps_l2 == 2.5
    assert certificate.protocol_rounds == 0


def test_variance_has_empty_gossip_set_and_zero_communication() -> None:
    adjacency = path_graph((1.0, 1.5))
    rows = OBJECTIVES["variance"].gossip_rows
    assert rows == ()
    stats = CommunicationStats()
    certificate = GossipController(
        MomentGossipState.from_graph(adjacency, rows, seed=0), stats
    ).certify(1, mode="adaptive")
    assert certificate.eps_l2 == 0.0
    assert stats.pairwise_events == 0
    assert stats.neighbor_messages == 0
    assert stats.scalar_transmissions == 0


def test_objective_sets_match_verified_coupling() -> None:
    assert OBJECTIVES["degree4"].gossip_rows == (2,)
    assert OBJECTIVES["R1"].gossip_rows == (2,)
    assert OBJECTIVES["R2"].gossip_rows == (2, 3, 4)
    assert OBJECTIVES["R2"].active_rows == (2, 3, 4)
