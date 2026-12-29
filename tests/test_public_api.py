"""Verify the public entry point, including behavior on invalid inputs."""

import numpy as np
import pytest

from distributed_opt import Tier1Config, Tier1Solver
from distributed_opt.graph import laplacian, make_connected_rgg


def cost(graph):
    eigenvalues = np.linalg.eigvalsh(laplacian(graph))
    gap = eigenvalues[:, None] - eigenvalues[None, :]
    return np.sum(gap**4 - gap**2)


@pytest.mark.parametrize("cap, decision", [(200, False), (400, True)])
def test_first_visit(cap, decision):
    graph, _ = make_connected_rgg(24, 1131)
    original = graph.copy()
    config = Tier1Config(
        max_pairwise_events=cap,
        eps_absolute=1e-12,
        certificate_policy="post_armijo",
        formal_weight_quantum=2.0**-41,
    )
    solver = Tier1Solver.from_graph(graph, config, seed=32)
    record = solver.step(0)
    assert record["pairwise_events_epoch"] == cap
    assert record["armijo_passed"]
    assert record["certificate_checks"] == 1
    threshold = record["gossip_margin"] + record["certificate_decrease_margin"]
    assert (-record["model_value"] >= threshold) == decision
    assert record["accepted"] == decision
    assert np.array_equal(graph, original)
    if decision:
        realized = cost(original) - cost(solver.adjacency)
        assert realized >= record["certificate_decrease_margin"]
        assert abs(realized + record["model_value"]) <= record["gossip_margin"]
        assert solver.adjacency.sum() == original.sum()
    else:
        assert record["reject_reason"] == "certificate"
        assert np.array_equal(solver.adjacency, original)


@pytest.mark.parametrize(
    "graph, message",
    [
        ([[0, 1, 1]], "square"),
        ([[0, 0], [0, 0]], "connected"),
        ([[0, 1], [2, 0]], "symmetric"),
        ([[0, np.inf], [np.inf, 0]], "finite"),
        ([[0, -1], [-1, 0]], "floor"),
        ([[0, 0.01], [0.01, 0]], "floor"),
        ([[1, 1], [1, 0]], "self-loops"),
    ],
)
def test_inadmissible_graph(graph, message):
    with pytest.raises(ValueError, match=message):
        Tier1Solver.from_graph(np.asarray(graph), Tier1Config())


def test_new_graph_cannot_discount_gossip_error():
    graph, _ = make_connected_rgg(24, 1131)
    with pytest.raises(ValueError, match="envelope_multiplier"):
        Tier1Solver.from_graph(graph, Tier1Config(envelope_multiplier=0.5))


@pytest.mark.parametrize("center", [-1, 24])
def test_invalid_center_keeps_gossip_state(center):
    graph, _ = make_connected_rgg(24, 1131)
    solver = Tier1Solver.from_graph(graph, Tier1Config())
    with pytest.raises(ValueError, match="center"):
        solver.step(center)
    assert solver.stats.scalar_transmissions == 0
    assert not solver.records
