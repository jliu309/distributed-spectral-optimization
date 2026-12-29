from __future__ import annotations

import json
import math
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import distributed_opt.projection as projection_module
import distributed_opt.solver as solver_module
from distributed_opt.gossip import (
    CommunicationStats,
    GossipController,
    MomentGossipState,
)
from distributed_opt.graph import (
    GraphSpec,
    apply_delta,
    apply_edge_weights,
    core_and_support,
    edge_index,
    induced_laplacian,
    local_moment_jacobian,
    make_connected_rgg,
    make_graph,
    model_value,
    moment_change,
    moments,
    moments_from_laplacian,
    project_budget,
    stable_local_moment_change,
    stable_local_moment_change_from_edge_delta,
)
from distributed_opt.objectives import OBJECTIVES
from distributed_opt.projection import (
    _prox_optimality_metrics,
    feasible_prox,
    project_bounded_simplex,
    stable_feasible_prox,
)
from distributed_opt.solver import (
    Tier1Config,
    Tier1ParallelSolver,
    Tier1Solver,
    active_trust_norm,
    robust_margin,
    worker_candidate,
)


@pytest.fixture(scope="module")
def post_armijo_precision_fixture() -> dict[str, object]:
    adjacency = make_graph(GraphSpec(family="rgg", n=100), 4_100_000).adjacency
    objective = OBJECTIVES["degree4"]
    center = 0
    _, support, edges = core_and_support(adjacency, center, objective.degree)
    before_laplacian = induced_laplacian(adjacency, support)
    truth = moments_from_laplacian(
        np.diag(adjacency.sum(axis=1)) - adjacency, objective.degree
    )
    jacobian = local_moment_jacobian(adjacency, support, edges, objective.degree)
    gradient = jacobian @ objective.symmetric_coupling[1:, :] @ truth
    projected_gradient = project_budget(gradient)
    alpha_start = min(1.0, 1.0 / np.linalg.norm(projected_gradient))
    weights = np.array([adjacency[left, right] for left, right in edges])
    return {
        "adjacency": adjacency,
        "objective": objective,
        "center": center,
        "support": support,
        "edges": edges,
        "before_laplacian": before_laplacian,
        "before_moments": moments_from_laplacian(before_laplacian, objective.degree),
        "truth": truth,
        "jacobian": jacobian,
        "projected_gradient": projected_gradient,
        "alpha_start": alpha_start,
        "weights": weights,
    }


@pytest.fixture(scope="module")
def small_step_fixture() -> dict[str, object]:
    payload = json.loads(
        (Path(__file__).parent / "fixtures" / "small_step.json").read_text()
    )
    adjacency = np.zeros(
        (int(payload["adjacency_size"]), int(payload["adjacency_size"]))
    )
    for left, right, weight in payload["weighted_edges"]:
        adjacency[int(left), int(right)] = float(weight)
        adjacency[int(right), int(left)] = float(weight)
    return {
        **payload,
        "adjacency": adjacency,
        "estimate": np.asarray(payload["estimate"], dtype=float),
        "truth": np.asarray(payload["truth"], dtype=float),
    }


def _precision_trial(
    fixture: dict[str, object], exponent: int
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    adjacency = np.asarray(fixture["adjacency"])
    edges = fixture["edges"]
    support = np.asarray(fixture["support"])
    objective = fixture["objective"]
    alpha = float(fixture["alpha_start"]) * 0.5**exponent
    delta = feasible_prox(
        np.asarray(fixture["weights"]),
        -alpha * np.asarray(fixture["projected_gradient"]),
        0.1,
    )
    updated = apply_delta(adjacency, edges, delta)
    stable = stable_local_moment_change(
        adjacency,
        updated,
        support,
        objective.degree,
        before_laplacian=np.asarray(fixture["before_laplacian"]),
        budget_preserving=True,
    )
    legacy = moment_change(
        adjacency,
        updated,
        support,
        objective.degree,
        before_moments=np.asarray(fixture["before_moments"]),
    )
    return alpha, delta, stable, legacy


def test_bounded_simplex_projection_budget_floor_and_kkt() -> None:
    values = np.array([-2.0, 0.1, 1.5, 4.0, 0.3])
    floor = 0.4
    total = 4.7
    projected = project_bounded_simplex(values, total, floor)
    assert projected.sum() == pytest.approx(total, abs=2e-14)
    assert np.all(projected >= floor - 2e-14)

    tolerance = 1e-12
    free = projected > floor + tolerance
    multipliers = values - projected
    assert np.ptp(multipliers[free]) < tolerance
    theta = multipliers[free][0]
    assert np.all(values[~free] - floor <= theta + tolerance)


def test_feasible_prox_handles_pinned_edge_counterexample() -> None:
    weights = np.array([0.1, 1.0, 1.0])
    tangent_delta = np.array([-0.6, 0.3, 0.3])
    projected = feasible_prox(weights, tangent_delta, 0.1)
    assert projected.sum() == pytest.approx(0.0, abs=2e-14)
    assert np.all(weights + projected >= 0.1 - 2e-14)
    assert projected[0] == pytest.approx(0.0, abs=2e-14)


def test_stable_feasible_prox_is_budget_neutral_floor_feasible_and_kkt() -> None:
    weights = np.array([0.1, 0.35, 0.8, 1.4])
    proposed = np.array([-0.7, -0.2, 0.3, 0.9])
    result = stable_feasible_prox(weights, proposed, 0.1)
    delta = result.delta
    candidate = result.candidate_weights
    budget_tolerance = (
        128.0
        * np.finfo(float).eps
        * max(float(np.linalg.norm(delta, ord=1)), np.finfo(float).tiny)
    )
    assert abs(math.fsum(float(value) for value in delta)) <= budget_tolerance
    assert result.applied_budget_residual <= budget_tolerance
    assert 0 <= result.correction_iterations <= 16
    assert np.min(candidate) >= 0.1
    assert result.materialization_passed is True
    assert result.materialization_residual <= result.materialization_tolerance
    assert result.prox_kkt_passed is True
    assert result.prox_kkt_residual <= result.prox_kkt_tolerance
    assert result.projection_vi_passed is True
    assert result.projection_vi_residual <= result.projection_vi_tolerance

    free = candidate > 0.1 + 1e-12
    multipliers = proposed - delta
    assert np.ptp(multipliers[free]) < 2e-14
    threshold = float(multipliers[free][0])
    assert np.all(proposed[~free] - (0.1 - weights[~free]) <= threshold + 2e-14)


def test_stable_prox_roundoff_correction_only_moves_projection_free_set() -> None:
    weights = np.array([100.0, 1.0, 0.1])
    proposed = np.array([1e-6, -1e-6, 0.0])
    result = stable_feasible_prox(weights, proposed, 0.1)
    assert result.correction_iterations > 0
    assert result.candidate_weights[2] == 0.1
    assert result.delta[2] == 0.0
    assert result.materialization_passed is True
    assert result.prox_kkt_passed is True
    assert result.projection_vi_passed is True


def test_stable_prox_rejects_ulp_error_large_relative_to_displacement() -> None:
    result = stable_feasible_prox(
        np.array([100.0, 1.0]),
        np.array([1e-14, -1e-14]),
        0.1,
    )
    assert result.materialization_passed is False
    assert result.materialization_residual > result.materialization_tolerance


def test_stable_prox_exact_budget_certificate_matches_dyadic_arithmetic() -> None:
    weights = np.array([100.0, 1.0, 0.1])
    proposed = np.array([1e-6, -1e-6, 0.0])
    result = stable_feasible_prox(weights, proposed, 0.1, exact_contract=True)
    exact_candidate_change = sum(
        (Fraction.from_float(float(value)) for value in result.candidate_weights),
        Fraction(0),
    ) - sum(
        (Fraction.from_float(float(value)) for value in weights),
        Fraction(0),
    )
    exact_delta_sum = sum(
        (Fraction.from_float(float(value)) for value in result.delta),
        Fraction(0),
    )
    assert result.exact_application_passed is True
    assert result.exact_budget_passed is True
    assert exact_candidate_change == 0
    assert exact_delta_sum == 0


def test_common_grid_uses_minimal_covering_power_of_two_quantum() -> None:
    weights = np.array([1.0, 1.0])
    proposed = np.array([1e-4, -1e-4])
    result = stable_feasible_prox(weights, proposed, 0.1, exact_contract=True)
    expected_quantum = max(
        np.max(np.abs(np.spacing(weights))),
        np.max(np.abs(np.spacing(result.candidate_weights))),
    )
    assert result.exact_grid_used is True
    assert result.exact_grid_attempts == 1
    assert result.exact_grid_quantum == expected_quantum
    assert math.frexp(float(result.exact_grid_quantum))[0] == 0.5
    assert result.exact_materialization_noop_fallback is False


def test_common_grid_handles_active_floor_without_budget_drift() -> None:
    weights = np.array([0.1, 1.0, 1.0])
    proposed = np.array([-1.0, 0.2, 0.4])
    result = stable_feasible_prox(weights, proposed, 0.1, exact_contract=True)
    assert result.exact_grid_used is True
    assert result.candidate_weights[0] == 0.1
    assert result.delta[0] == 0.0
    assert math.fsum(float(value) for value in result.delta) == 0.0
    assert result.exact_budget_passed is True
    assert result.exact_application_passed is True


def test_common_grid_integer_overflow_fails_closed() -> None:
    weights = np.array([1.0, 1.0])
    intended = np.array([1e308, -1e308])
    assert (
        projection_module._common_grid_budget_materialization(
            intended, weights.copy(), weights, 0.1
        )
        is None
    )


def test_common_grid_adversarial_application_audit_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = projection_module._exact_applied_delta

    def failed_audit(candidate, weights):
        applied, _, error = original(candidate, weights)
        return applied, False, max(error, np.finfo(float).tiny)

    monkeypatch.setattr(projection_module, "_exact_applied_delta", failed_audit)
    result = stable_feasible_prox(
        np.array([1.0, 1.0]),
        np.array([1e-4, -1e-4]),
        0.1,
        exact_contract=True,
        formal_weight_quantum=2.0**-41,
    )
    assert result.exact_grid_used is False
    assert result.exact_application_passed is False
    assert math.isinf(result.normal_cone_residual_upper)


def test_normal_cone_residual_upper_bounds_exact_projection_distance() -> None:
    weights = np.array([0.75, 1.25])
    proposed = np.array([1.0e-14, -1.0e-14])
    result = stable_feasible_prox(weights, proposed, 0.1, exact_contract=True)
    assert result.exact_budget_passed is True
    # Both coordinates are free, so the exact hyperplane projection is
    # proposed minus its exact rational mean.
    exact_proposed = [Fraction.from_float(float(value)) for value in proposed]
    exact_mean = sum(exact_proposed, Fraction(0)) / 2
    exact_projection = [value - exact_mean for value in exact_proposed]
    exact_delta = [Fraction.from_float(float(value)) for value in result.delta]
    squared_distance = sum(
        (
            (actual - exact) ** 2
            for actual, exact in zip(exact_delta, exact_projection, strict=True)
        ),
        Fraction(0),
    )
    distance = math.sqrt(float(squared_distance))
    assert distance <= result.normal_cone_residual_upper
    assert result.projection_distance_upper == result.normal_cone_residual_upper


def test_normal_cone_residual_upper_bounds_active_face_projection() -> None:
    weights = np.array([0.1, 1.0, 1.0])
    proposed = np.array([-1.0, 0.2, 0.4])
    result = stable_feasible_prox(weights, proposed, 0.1, exact_contract=True)
    assert result.exact_budget_passed is True
    assert result.candidate_weights[0] == 0.1
    exact_proposed = [Fraction.from_float(float(value)) for value in proposed]
    free_mean = (exact_proposed[1] + exact_proposed[2]) / 2
    exact_projection = [
        Fraction(0),
        exact_proposed[1] - free_mean,
        exact_proposed[2] - free_mean,
    ]
    exact_delta = [Fraction.from_float(float(value)) for value in result.delta]
    squared_distance = sum(
        (
            (actual - exact) ** 2
            for actual, exact in zip(exact_delta, exact_projection, strict=True)
        ),
        Fraction(0),
    )
    assert math.sqrt(float(squared_distance)) <= (result.normal_cone_residual_upper)


def test_active_ulp_budget_closure_uses_actual_normal_cone() -> None:
    weights = np.array([0.1, 0.35, 0.8, 1.4])
    proposed = np.array([-0.7, -0.2, 0.3, 0.9])
    result = stable_feasible_prox(weights, proposed, 0.1, exact_contract=True)
    assert result.exact_budget_passed is True
    assert result.exact_application_passed is True
    assert result.exact_grid_used is True
    assert np.any(result.candidate_weights[:2] > 0.1)
    exact_change = sum(
        (Fraction.from_float(float(value)) for value in result.delta),
        Fraction(0),
    )
    assert exact_change == 0

    floor = Fraction.from_float(0.1)
    exact_weights = [Fraction.from_float(float(value)) for value in weights]
    exact_proposed = [Fraction.from_float(float(value)) for value in proposed]
    lower = [floor - value for value in exact_weights]
    threshold = (lower[0] + lower[1] + exact_proposed[2] + exact_proposed[3]) / 2
    exact_projection = [
        lower[0],
        lower[1],
        exact_proposed[2] - threshold,
        exact_proposed[3] - threshold,
    ]
    exact_delta = [Fraction.from_float(float(value)) for value in result.delta]
    squared_distance = sum(
        (
            (actual - exact) ** 2
            for actual, exact in zip(exact_delta, exact_projection, strict=True)
        ),
        Fraction(0),
    )
    assert math.sqrt(float(squared_distance)) <= (result.normal_cone_residual_upper)
    # The moved coordinate is actually free, so the certificate must expose
    # the normal-cone discontinuity instead of reusing logical activity.
    assert result.normal_cone_residual_upper > 0.1


def test_unmatched_ulp_lattice_falls_back_to_audited_noop() -> None:
    weights = np.array([1.2072307900579127, 0.9423327152303577, 0.8877994992440578])
    proposed = np.array([-0.3635434485208388, 1.1292822349541116, -2.181440137598434])
    result = stable_feasible_prox(weights, proposed, 0.1, exact_contract=True)
    assert result.exact_materialization_noop_fallback is True
    assert np.array_equal(result.candidate_weights, weights)
    assert np.array_equal(result.delta, np.zeros_like(weights))
    assert result.exact_budget_passed is True
    assert result.exact_application_passed is True
    assert result.normal_cone_residual_upper > 0.0


def test_binade_congruence_hole_is_unresolved() -> None:
    fixture = json.loads(
        (Path(__file__).parent / "fixtures" / "grid_rounding.json").read_text()
    )
    weights = np.asarray(fixture["weights"], dtype=float)
    proposed = np.asarray(fixture["proposed"], dtype=float)
    result = stable_feasible_prox(
        weights,
        proposed,
        float(fixture["weight_floor"]),
        exact_contract=True,
    )
    assert result.exact_grid_used is False
    assert result.exact_materialization_noop_fallback is True
    assert np.array_equal(result.candidate_weights, weights)

    raw_candidate = np.asarray(fixture["raw_candidate_weights"], dtype=float)
    raw_delta = raw_candidate - weights
    fine_quantum = abs(float(np.spacing(weights[22])))
    assert weights[22] < 0.5 < raw_candidate[22]
    assert math.fsum(float(value) for value in raw_delta) == (3.0 * fine_quantum)
    assert float(np.min(np.abs(np.spacing(raw_candidate)))) == (2.0 * fine_quantum)

    fixed = stable_feasible_prox(
        weights,
        proposed,
        float(fixture["weight_floor"]),
        exact_contract=True,
        formal_weight_quantum=2.0**-41,
    )
    assert fixed.exact_grid_used is False
    assert fixed.exact_materialization_noop_fallback is True


def test_fixed_grid_uses_absolute_units_without_quantum_doubling() -> None:
    quantum = 2.0**-41
    weights = np.array([1.0, 4.0])
    result = stable_feasible_prox(
        weights,
        np.array([2.0, -2.0]),
        0.1,
        exact_contract=True,
        formal_weight_quantum=quantum,
    )
    assert result.exact_grid_used is True
    assert result.exact_grid_quantum == quantum
    assert result.exact_grid_attempts == 1
    assert result.exact_materialization_noop_fallback is False
    assert math.fsum(float(value) for value in result.delta) == 0.0
    assert np.array_equal(
        result.candidate_weights / quantum,
        np.rint(result.candidate_weights / quantum),
    )


def test_fixed_grid_floor_is_the_actual_active_face() -> None:
    quantum = 2.0**-41
    floor_units = projection_module._ceil_grid_units(0.1, quantum)
    grid_floor = floor_units * quantum
    result = stable_feasible_prox(
        np.array([1.0, 1.0]),
        np.array([-2.0, 2.0]),
        grid_floor,
        exact_contract=True,
        formal_weight_quantum=quantum,
    )
    assert 0.1 <= grid_floor < 0.1 + quantum
    assert result.candidate_weights[0] == grid_floor
    assert result.exact_floor_passed is True
    assert result.normal_cone_residual_upper < 1e-11


def test_fixed_grid_rejects_off_grid_incumbent() -> None:
    result = stable_feasible_prox(
        np.array([np.nextafter(1.0, np.inf), 1.0]),
        np.array([1e-4, -1e-4]),
        0.1,
        exact_contract=True,
        formal_weight_quantum=2.0**-41,
    )
    assert result.exact_grid_used is False
    assert result.exact_materialization_noop_fallback is True


def test_fixed_grid_rejects_non_power_of_two_quantum() -> None:
    with pytest.raises(ValueError, match="power of two"):
        stable_feasible_prox(
            np.array([1.0, 1.0]),
            np.array([1e-4, -1e-4]),
            0.1,
            exact_contract=True,
            formal_weight_quantum=3e-13,
        )


def test_fixed_grid_extreme_unit_overflow_fails_closed() -> None:
    result = stable_feasible_prox(
        np.array([1.0, 1.0]),
        np.array([1e-4, -1e-4]),
        0.1,
        exact_contract=True,
        formal_weight_quantum=np.finfo(float).smallest_subnormal,
    )
    assert result.exact_grid_used is False
    assert result.exact_materialization_noop_fallback is True


@pytest.mark.parametrize(("ratio", "expected"), [(0.9, True), (1.1, False)])
def test_materialized_prox_kkt_backward_error_ratio_boundary(
    ratio: float, expected: bool
) -> None:
    proposed = np.array([1e-4, -1e-4])
    base_candidate = np.array([1.0, 1.0])
    scale = 1e-4
    tolerance = 8.0 * math.sqrt(2.0) * math.sqrt(np.finfo(float).eps) * scale
    ulp_allowance = 8.0 * abs(np.spacing(base_candidate[0]))
    mismatch = ratio * tolerance + ulp_allowance
    applied = np.array([proposed[0] + 2.0 * mismatch, proposed[1]])
    candidate = base_candidate + applied
    metrics = _prox_optimality_metrics(
        proposed,
        applied,
        applied,
        candidate,
        0.1,
        np.ones(2, dtype=bool),
    )
    residual, measured_tolerance, passed = metrics[:3]
    assert residual / measured_tolerance == pytest.approx(ratio, rel=2e-3)
    assert passed is expected


@pytest.mark.parametrize(("ratio", "expected"), [(0.9, True), (1.1, False)])
def test_prox_materialization_backward_error_ratio_boundary(
    ratio: float, expected: bool
) -> None:
    intended = np.array([1e-4, -1e-4])
    scale = float(np.linalg.norm(intended))
    tolerance = 256.0 * math.sqrt(2.0) * math.sqrt(np.finfo(float).eps) * scale
    error = ratio * tolerance / math.sqrt(2.0)
    applied = intended + np.array([error, -error])
    metrics = _prox_optimality_metrics(
        intended,
        intended,
        applied,
        1.0 + applied,
        0.1,
        np.ones(2, dtype=bool),
    )
    residual, measured_tolerance, passed = metrics[6:9]
    assert residual / measured_tolerance == pytest.approx(ratio, rel=2e-3)
    assert passed is expected


def test_stable_prox_allows_logically_active_weight_one_ulp_above_floor() -> None:
    weights = np.array([0.3511206112061121, 1.0])
    proposed = np.array([-1.0, 1.0])
    result = stable_feasible_prox(weights, proposed, 0.1, exact_contract=True)
    assert result.candidate_weights[0] >= 0.1
    assert result.exact_budget_passed is True

    one_ulp_candidate = weights + result.intended_delta
    one_ulp_candidate[0] = np.nextafter(0.1, np.inf)
    metrics = _prox_optimality_metrics(
        proposed,
        result.intended_delta,
        one_ulp_candidate - weights,
        one_ulp_candidate,
        0.1,
        np.array([False, True]),
    )
    assert one_ulp_candidate[0] - 0.1 <= 8.0 * abs(np.spacing(one_ulp_candidate[0]))
    assert metrics[2] is True
    assert metrics[5] is True


def test_stable_prox_candidate_and_delta_share_an_exact_application_contract() -> None:
    weights = np.array([1.9112085533806242, 0.25445358642348637, 0.6451395118372755])
    proposed = np.array([2.3243384371950517, -3.7221635563972812, -4.550315996282887])
    result = stable_feasible_prox(weights, proposed, 0.1, exact_contract=True)
    assert result.exact_application_passed is True
    assert result.exact_budget_passed is True
    assert np.array_equal(weights + result.delta, result.candidate_weights)
    adjacency = np.array(
        [
            [0.0, weights[0], weights[2]],
            [weights[0], 0.0, weights[1]],
            [weights[2], weights[1], 0.0],
        ]
    )
    edges = [(0, 1), (1, 2), (0, 2)]
    updated = apply_edge_weights(adjacency, edges, result.candidate_weights)
    committed = np.array([updated[left, right] for left, right in edges])
    assert np.array_equal(committed, result.candidate_weights)


def test_cached_before_moments_match_uncached_change() -> None:
    adjacency, _ = make_connected_rgg(18, seed=616)
    _, support, edges = core_and_support(adjacency, center=3, degree=4)
    delta = np.linspace(-0.02, 0.02, len(edges))
    delta -= delta.mean()
    updated = apply_delta(adjacency, edges, delta)
    before = moments_from_laplacian(induced_laplacian(adjacency, support), 4)
    uncached = moment_change(adjacency, updated, support, 4)
    cached = moment_change(adjacency, updated, support, 4, before_moments=before)
    assert np.array_equal(cached, uncached)


def test_scaled_and_legacy_line_search_starts() -> None:
    adjacency, _ = make_connected_rgg(14, 51)
    objective = OBJECTIVES["R2"]
    estimate = np.zeros(objective.degree + 1)
    estimate[0] = len(adjacency)
    estimate[1] = adjacency.sum()
    estimate[[2, 3, 4]] = np.array([120.0, 950.0, 8200.0])
    scaled = worker_candidate(
        adjacency,
        3,
        estimate,
        0.0,
        Tier1Config(
            objective=objective,
            line_search="scaled",
            step_policy="legacy_tangent",
        ),
    )
    legacy = worker_candidate(
        adjacency,
        3,
        estimate,
        0.0,
        Tier1Config(
            objective=objective,
            line_search="legacy_fixed",
            step_policy="legacy_tangent",
        ),
    )
    assert scaled["alpha_start"] == pytest.approx(min(1.0, 1.0 / scaled["norm_Pg"]))
    assert scaled["alpha_stop"] == pytest.approx(scaled["alpha_start"] * 1e-9)
    assert legacy["alpha_start"] == 1.0
    assert legacy["alpha_stop"] == pytest.approx(1e-9)


def test_sequential_active_and_parallel_full_trust_norms() -> None:
    Delta = np.array([0.0, 0.0, 3.0, 4.0, 0.0, 100.0, -200.0])
    objective = OBJECTIVES["R2"]
    assert active_trust_norm(Delta, objective, 1) == pytest.approx(5.0)
    assert active_trust_norm(Delta, objective, 1, "legacy_full") == pytest.approx(
        np.linalg.norm(Delta)
    )
    assert active_trust_norm(Delta, objective, 2) == pytest.approx(
        np.linalg.norm(Delta)
    )


def test_multiscalar_margin_uses_l2_envelope() -> None:
    objective = OBJECTIVES["R2"]
    Delta = np.array([0.0, 0.0, 1.0, -2.0, 3.0, 0.0, 0.0])
    eps_l2 = 5.0
    gossip_margin, cross_margin, total = robust_margin(
        Delta, objective, eps_l2, k_parallel=1, tau=7.0
    )
    coefficient = (objective.C + objective.C.T) @ Delta
    expected = np.linalg.norm(coefficient[[2, 3, 4]]) * eps_l2
    assert gossip_margin == pytest.approx(expected)
    assert cross_margin == 0.0
    assert total == pytest.approx(expected)


def test_absolute_margin_clamps_envelope() -> None:
    adjacency, _ = make_connected_rgg(12, 73)
    objective = OBJECTIVES["degree4"]
    estimate = objective.assemble_estimate(12, adjacency.sum(), np.array([250.0]))
    result = worker_candidate(
        adjacency,
        0,
        estimate,
        0.25,
        Tier1Config(
            objective=objective,
            eps_absolute=2.0,
            step_policy="legacy_tangent",
        ),
    )
    assert result["eps_used"] == 2.0
    assert result["eps_clamped"]


def test_relative_margin_multiplies_envelope_before_absolute_clamp() -> None:
    adjacency, _ = make_connected_rgg(12, 74)
    objective = OBJECTIVES["degree4"]
    estimate = objective.assemble_estimate(12, adjacency.sum(), np.array([250.0]))
    result = worker_candidate(
        adjacency,
        0,
        estimate,
        0.25,
        Tier1Config(
            objective=objective,
            envelope_multiplier=5.0,
            eps_absolute=0.5,
            step_policy="legacy_tangent",
        ),
    )
    assert result["eps_used"] == 1.25
    assert not result["eps_clamped"]


@pytest.mark.parametrize("name", ["variance", "degree4", "R1", "R2"])
def test_envelope_certified_small_run_has_no_harmful_accepts(name: str) -> None:
    adjacency, _ = make_connected_rgg(12, 900 + len(name))
    objective = OBJECTIVES[name]
    stats = CommunicationStats()
    state = MomentGossipState.from_graph(adjacency, objective.gossip_rows, seed=11)
    config = Tier1Config(
        objective=objective,
        gossip_mode="adaptive",
        target_rel_eps=1e-3,
        max_pairwise_events=400,
        step_policy="legacy_tangent",
        line_search="scaled",
        test_mode=True,
    )
    solver = Tier1Solver(adjacency, GossipController(state, stats), config)
    records = solver.run(1, seed=29)
    accepted = [record for record in records if record["accepted"]]
    assert all(record["true_objective_change"] <= 1e-8 for record in accepted)
    assert stats.accepted_steps == len(accepted)
    if name == "variance":
        assert stats.neighbor_messages == 0
        assert accepted


def test_post_armijo_certificate_is_checked_once_without_certificate_backtracking() -> (
    None
):
    adjacency, _ = make_connected_rgg(12, 1117)
    objective = OBJECTIVES["degree4"]
    truth = moments_from_laplacian(
        np.diag(adjacency.sum(axis=1)) - adjacency, objective.degree
    )
    estimate = objective.assemble_estimate(
        len(adjacency), adjacency.sum(), truth[np.array(objective.gossip_rows)]
    )
    result = worker_candidate(
        adjacency,
        0,
        estimate,
        1e12,
        Tier1Config(
            objective=objective,
            step_policy="feasible_prox",
            certificate_policy="post_armijo",
            certificate_decrease_c=0.125,
        ),
    )
    assert result["armijo_passed"]
    assert result["line_search_unbounded"] is True
    assert result["alpha_stop"] is None
    assert not result["accepted"]
    assert result["reject_reason"] == "certificate"
    assert result["line_search_trials"] == result["backtracks"] + 1
    assert result["certificate_threshold"] == pytest.approx(
        -0.125
        * float(np.asarray(result["candidate_delta"]) @ result["candidate_delta"])
        / float(result["alpha"])
        - float(result["total_margin"])
    )
    assert result["certificate_decrease_margin"] == pytest.approx(
        0.125
        * float(np.asarray(result["candidate_delta"]) @ result["candidate_delta"])
        / float(result["alpha"])
    )


def test_cancellation_on_three_node_path() -> None:
    # Subtracting eigensolver outputs at tiny steps can give either sign
    # across LAPACK builds. This example has an analytic second moment.
    graph = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    t = 2.0**-40
    edges = [(0, 1), (1, 2)]
    delta = np.array([t, -t])
    # tr(L^2) = 3 * ((1+t)^2 + (1-t)^2) + 4 = 10 + 6 t^2.
    exact_change = 6 * t**2
    assert (10.0 + exact_change) - 10.0 == 0.0
    stable = stable_local_moment_change_from_edge_delta(
        graph, np.arange(3), edges, delta, 2, budget_preserving=True
    )
    assert stable[2] == exact_change


def test_no_q_post_armijo_rejects_failed_strict_materialization(
    post_armijo_precision_fixture: dict[str, object],
) -> None:
    fixture = post_armijo_precision_fixture
    objective = fixture["objective"]
    alpha, delta, stable, _ = _precision_trial(fixture, 44)
    gradient = np.asarray(fixture["projected_gradient"])
    truth = np.asarray(fixture["truth"])
    armijo_rhs = 0.25 * float(gradient @ delta)
    stable_value = model_value(stable, truth, objective.C)
    assert stable_value <= armijo_rhs

    result = worker_candidate(
        np.asarray(fixture["adjacency"]),
        int(fixture["center"]),
        truth,
        0.0,
        Tier1Config(
            objective=objective,
            alpha_max=alpha,
            step_policy="feasible_prox",
            certificate_policy="post_armijo",
            certificate_decrease_c=0.125,
        ),
    )
    assert result["accepted"] is False
    assert result["line_search_trials"] == 1
    assert result["alpha"] == pytest.approx(alpha)
    assert result["reject_reason"] == "candidate_projection_inconsistent"
    assert result["prox_materialization_passed"] is False
    assert float(result["prox_materialization_residual"]) > float(
        result["prox_materialization_tolerance"]
    )
    assert "prox_materialization" in str(result["candidate_consistency_detail"])
    assert "branch" not in result
    assert "rho" not in result


@pytest.mark.parametrize(
    "failed_check", ["prox_materialization", "prox_kkt", "projection_vi"]
)
def test_no_q_post_armijo_enforces_strict_v1_prox_audits(
    post_armijo_precision_fixture: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    failed_check: str,
) -> None:
    original_prox = solver_module.stable_feasible_prox

    def invalid_prox(weights, proposed_delta, weight_floor, **kwargs):
        assert kwargs["exact_contract"] is False
        assert kwargs["formal_weight_quantum"] is None
        prox = original_prox(weights, proposed_delta, weight_floor, **kwargs)
        if failed_check == "prox_materialization":
            return replace(prox, materialization_passed=False)
        if failed_check == "prox_kkt":
            return replace(prox, prox_kkt_passed=False)
        return replace(prox, projection_vi_passed=False)

    monkeypatch.setattr(solver_module, "stable_feasible_prox", invalid_prox)
    fixture = post_armijo_precision_fixture
    result = worker_candidate(
        np.asarray(fixture["adjacency"]),
        int(fixture["center"]),
        np.asarray(fixture["truth"]),
        0.0,
        Tier1Config(
            objective=fixture["objective"],
            step_policy="feasible_prox",
            certificate_policy="post_armijo",
            certificate_decrease_c=0.125,
        ),
    )
    assert result["accepted"] is False
    assert result["reject_reason"] == "candidate_projection_inconsistent"
    assert failed_check in str(result["candidate_consistency_detail"])
    assert "branch" not in result


def test_post_armijo_passes_exact_contract_only_with_fixed_q(
    post_armijo_precision_fixture: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = post_armijo_precision_fixture
    calls: list[dict[str, object]] = []
    original_prox = solver_module.stable_feasible_prox

    def observed_prox(weights, proposed_delta, weight_floor, **kwargs):
        calls.append(dict(kwargs))
        return original_prox(weights, proposed_delta, weight_floor, **kwargs)

    monkeypatch.setattr(solver_module, "stable_feasible_prox", observed_prox)
    base = {
        "objective": fixture["objective"],
        "step_policy": "feasible_prox",
        "certificate_policy": "post_armijo",
        "certificate_decrease_c": 0.125,
    }
    worker_candidate(
        np.asarray(fixture["adjacency"]),
        int(fixture["center"]),
        np.asarray(fixture["truth"]),
        0.0,
        Tier1Config(**base),
    )
    assert calls[-1] == {
        "exact_contract": False,
        "formal_weight_quantum": None,
    }

    quantum = 2.0**-41
    worker_candidate(
        np.asarray(fixture["adjacency"]),
        int(fixture["center"]),
        np.asarray(fixture["truth"]),
        0.0,
        Tier1Config(**base, formal_weight_quantum=quantum),
        formal_weight_quantum=quantum,
    )
    assert calls[-1] == {
        "exact_contract": True,
        "formal_weight_quantum": quantum,
    }


def test_stable_moment_change_matches_jacobian_to_first_order(
    post_armijo_precision_fixture: dict[str, object],
) -> None:
    fixture = post_armijo_precision_fixture
    _, delta, stable, _ = _precision_trial(fixture, 24)
    linearized = np.zeros_like(stable)
    linearized[1:] = np.asarray(fixture["jacobian"]).T @ delta
    error = float(np.linalg.norm(stable - linearized))
    assert error <= 1e-3 * float(np.linalg.norm(delta))


def test_stable_moment_change_matches_direct_difference_at_moderate_step(
    post_armijo_precision_fixture: dict[str, object],
) -> None:
    _, _, stable, direct = _precision_trial(post_armijo_precision_fixture, 4)
    assert stable == pytest.approx(direct, rel=1e-9, abs=1e-8)


def test_edge_delta_moment_change_matches_direct_difference_at_moderate_step(
    post_armijo_precision_fixture: dict[str, object],
) -> None:
    fixture = post_armijo_precision_fixture
    alpha = float(fixture["alpha_start"]) * 0.5**4
    prox = stable_feasible_prox(
        np.asarray(fixture["weights"]),
        -alpha * np.asarray(fixture["projected_gradient"]),
        0.1,
    )
    adjacency = np.asarray(fixture["adjacency"])
    updated = apply_edge_weights(adjacency, fixture["edges"], prox.candidate_weights)
    edge_change = stable_local_moment_change_from_edge_delta(
        adjacency,
        np.asarray(fixture["support"]),
        fixture["edges"],
        prox.delta,
        fixture["objective"].degree,
        before_laplacian=np.asarray(fixture["before_laplacian"]),
        budget_preserving=True,
    )
    direct = moment_change(
        adjacency,
        updated,
        np.asarray(fixture["support"]),
        fixture["objective"].degree,
        before_moments=np.asarray(fixture["before_moments"]),
    )
    assert edge_change == pytest.approx(direct, rel=1e-9, abs=1e-8)
    assert edge_change[0] == 0.0
    assert edge_change[1] == 0.0


@pytest.mark.parametrize(
    ("edges", "delta", "message"),
    [
        ([(0, 1)], np.array([np.nan]), "must be finite"),
        ([(0, 0)], np.array([0.0]), "self-loops"),
        ([(0, 1), (1, 0)], np.array([0.0, 0.0]), "must be unique"),
    ],
)
def test_edge_delta_moment_change_rejects_ambiguous_inputs(
    edges: list[tuple[int, int]], delta: np.ndarray, message: str
) -> None:
    adjacency = np.zeros((2, 2))
    with pytest.raises(ValueError, match=message):
        stable_local_moment_change_from_edge_delta(
            adjacency,
            np.arange(2),
            edges,
            delta,
            2,
            budget_preserving=True,
        )


def test_small_step_candidate_has_finite_armijo_search_and_one_certificate(
    small_step_fixture: dict[str, object],
) -> None:
    fixture = small_step_fixture
    result = worker_candidate(
        np.asarray(fixture["adjacency"]),
        int(fixture["center"]),
        np.asarray(fixture["estimate"]),
        float(fixture["eps_envelope"]),
        Tier1Config(
            objective=OBJECTIVES["degree4"],
            c1=0.25,
            beta=0.5,
            alpha_max=1.0,
            tau=1e6,
            eps_absolute=1e-12,
            step_policy="feasible_prox",
            certificate_policy="post_armijo",
            certificate_decrease_c=0.125,
            test_mode=True,
        ),
        truth_for_test=np.asarray(fixture["truth"]),
    )
    assert result["accepted"] is True
    assert result["reject_reason"] == ""
    assert result["armijo_passed"] is True
    assert result["certificate_passed"] is True
    assert result["certificate_checks"] == 1
    assert 1 < int(result["line_search_trials"]) < 64
    # The first step is interior, so the mapping norm equals the norm
    # of the gradient projected onto the zero-sum subspace. Check this
    # identity tightly in the current arithmetic before comparing builds.
    adjacency = np.asarray(fixture["adjacency"])
    _, support, edges = core_and_support(adjacency, int(fixture["center"]), 4)
    jacobian = local_moment_jacobian(adjacency, support, edges, 4)
    coupling = OBJECTIVES["degree4"].symmetric_coupling[1:, :]
    gradient = jacobian @ coupling @ np.asarray(fixture["estimate"])
    projected = gradient - gradient.mean()
    weights = np.array([adjacency[i, j] for i, j in edges])
    assert np.min(weights - result["alpha_start"] * projected) > result["weight_floor"]
    mapping = float(result["initial_candidate_mapping_norm"])
    assert mapping == pytest.approx(np.linalg.norm(projected), rel=1e-12, abs=0.0)

    # Centering entries near 1.56e6 leaves a norm of only 0.033. BLAS
    # reduction order affects the uncentered scale. Allow one ulp of the
    # raw gradient norm when comparing to the archived reference.
    assert mapping == pytest.approx(
        fixture["initial_candidate_mapping_norm"],
        abs=math.ulp(float(np.linalg.norm(gradient))),
        rel=0.0,
    )
    assert float(result["applied_delta_residual"]) <= float(
        result["applied_delta_tolerance"]
    )
    assert float(result["applied_budget_residual"]) <= float(
        result["applied_budget_tolerance"]
    )
    assert float(result["applied_floor_residual"]) == 0.0
    assert 0 <= int(result["prox_correction_iterations"]) <= 16
    assert result["prox_materialization_passed"] is True
    assert float(result["prox_materialization_residual"]) <= float(
        result["prox_materialization_tolerance"]
    )
    assert result["prox_kkt_passed"] is True
    assert float(result["prox_kkt_residual"]) <= float(result["prox_kkt_tolerance"])
    assert result["projection_vi_passed"] is True
    assert float(result["projection_vi_residual"]) <= float(
        result["projection_vi_tolerance"]
    )
    assert float(result["true_objective_change"]) < 0.0


@pytest.mark.parametrize(
    "failed_check",
    [
        "exact_budget",
        "exact_application",
        "exact_floor",
        "exact_budget_incumbent_fallback",
        "normal_cone",
    ],
)
def test_formal_candidate_rejects_failed_exact_prox_certificate(
    post_armijo_precision_fixture: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    failed_check: str,
) -> None:
    original_prox = solver_module.stable_feasible_prox

    def invalid_prox(weights, proposed_delta, weight_floor, **kwargs):
        prox = original_prox(weights, proposed_delta, weight_floor, **kwargs)
        if failed_check == "exact_budget":
            return replace(prox, exact_budget_passed=False)
        if failed_check == "exact_application":
            return replace(prox, exact_application_passed=False)
        if failed_check == "exact_floor":
            return replace(prox, exact_floor_passed=False)
        if failed_check == "exact_budget_incumbent_fallback":
            return replace(prox, exact_materialization_noop_fallback=True)
        return replace(prox, normal_cone_residual_upper=math.inf)

    monkeypatch.setattr(solver_module, "stable_feasible_prox", invalid_prox)
    fixture = post_armijo_precision_fixture
    result = worker_candidate(
        np.asarray(fixture["adjacency"]),
        int(fixture["center"]),
        np.asarray(fixture["truth"]),
        0.0,
        Tier1Config(
            objective=fixture["objective"],
            step_policy="feasible_prox",
            certificate_policy="post_armijo",
            certificate_decrease_c=0.125,
            formal_weight_quantum=2.0**-41,
        ),
        formal_weight_quantum=2.0**-41,
    )
    assert result["accepted"] is False
    assert result["reject_reason"] == "candidate_projection_inconsistent"
    assert failed_check in str(result["candidate_consistency_detail"])


def test_formal_candidate_rejects_inconsistent_float64_application(
    post_armijo_precision_fixture: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_apply = solver_module.apply_edge_weights

    def corrupt_apply(adjacency, edges, edge_weights):
        updated = original_apply(adjacency, edges, edge_weights)
        left, right = edges[0]
        updated[left, right] += 1e-8
        updated[right, left] += 1e-8
        return updated

    monkeypatch.setattr(solver_module, "apply_edge_weights", corrupt_apply)
    fixture = post_armijo_precision_fixture
    result = worker_candidate(
        np.asarray(fixture["adjacency"]),
        int(fixture["center"]),
        np.asarray(fixture["truth"]),
        0.0,
        Tier1Config(
            objective=fixture["objective"],
            step_policy="feasible_prox",
            certificate_policy="post_armijo",
            certificate_decrease_c=0.125,
        ),
    )
    assert result["accepted"] is False
    assert result["reject_reason"] == "candidate_application_inconsistent"
    assert float(result["applied_delta_residual"]) > float(
        result["applied_delta_tolerance"]
    )


def test_formal_solver_commits_certified_candidate_weights_exactly() -> None:
    adjacency, _ = make_connected_rgg(12, 1124)
    objective = OBJECTIVES["variance"]
    state = MomentGossipState.from_graph(adjacency, objective.gossip_rows, seed=31)
    solver = Tier1Solver(
        adjacency,
        GossipController(state),
        Tier1Config(
            objective=objective,
            step_policy="feasible_prox",
            certificate_policy="post_armijo",
            certificate_decrease_c=0.125,
            test_mode=True,
        ),
    )
    record = solver.step(0)
    assert record["accepted"] is True
    committed = np.array(
        [solver.adjacency[left, right] for left, right in record["edges"]]
    )
    assert np.array_equal(committed, record["candidate_edge_weights"])
    assert float(record["applied_delta_residual"]) == 0.0
    assert float(record["applied_budget_residual"]) == 0.0
    recomputed = moments_from_laplacian(
        np.diag(solver.adjacency.sum(axis=1)) - solver.adjacency,
        objective.degree,
    )
    assert np.linalg.norm(np.asarray(solver._truth) - recomputed) <= (
        1e-10 * max(np.linalg.norm(recomputed), 1.0)
    )


def test_formal_fixed_grid_fresh_sweep_preserves_global_integer_budget() -> None:
    quantum = 2.0**-41
    adjacency, _ = make_connected_rgg(12, 1131)
    objective = OBJECTIVES["variance"]
    state = MomentGossipState.from_graph(adjacency, objective.gossip_rows, seed=32)
    solver = Tier1Solver(
        adjacency,
        GossipController(state),
        Tier1Config(
            objective=objective,
            step_policy="feasible_prox",
            certificate_policy="post_armijo",
            certificate_decrease_c=0.125,
            formal_weight_quantum=quantum,
            test_mode=True,
        ),
    )
    initial_units = int(solver.formal_weight_grid_total_units)
    records = solver.run(1, selection="round_robin")
    materialized = [row for row in records if "prox_exact_grid_used" in row]
    assert materialized
    assert all(row["prox_exact_grid_used"] is True for row in materialized)
    assert all(
        row["prox_exact_materialization_noop_fallback"] is False for row in materialized
    )
    assert all(row["formal_grid_application_passed"] is True for row in materialized)
    assert all(row["formal_grid_local_budget_passed"] is True for row in materialized)
    assert solver.formal_weight_grid_initial_passed is True
    assert solver.formal_weight_grid_source == "explicit_quantum"
    assert 0.1 <= float(solver.formal_grid_floor) < 0.1 + quantum

    upper = solver.adjacency[np.triu_indices(len(adjacency), k=1)]
    final_weights = upper[upper != 0.0]
    final_units = projection_module._exact_grid_units(final_weights, quantum)
    assert final_units is not None
    assert sum(int(value) for value in final_units) == initial_units


def test_fresh_fixed_grid_has_no_materialization_fallback() -> None:
    quantum = 2.0**-41
    adjacency = make_graph(GraphSpec(family="rgg", n=100), 4_100_000).adjacency
    objective = OBJECTIVES["degree4"]
    config = Tier1Config(
        objective=objective,
        step_policy="feasible_prox",
        certificate_policy="post_armijo",
        certificate_decrease_c=0.125,
        formal_weight_quantum=quantum,
        test_mode=True,
    )
    records: list[dict[str, object]] = []
    for center in range(65):
        truth = moments(adjacency, objective.degree)
        record = worker_candidate(
            adjacency,
            center,
            truth,
            0.0,
            config,
            truth_for_test=truth,
            formal_weight_quantum=quantum,
            formal_weight_grid_source="explicit_quantum",
        )
        records.append(record)
        if record["accepted"]:
            adjacency = apply_edge_weights(
                adjacency,
                record["edges"],
                np.asarray(record["candidate_edge_weights"]),
            )

    materialized = [row for row in records if "prox_exact_grid_used" in row]
    assert len(materialized) == 63
    assert all(
        row["prox_exact_materialization_noop_fallback"] is False for row in materialized
    )
    assert all(row["branch"] != "unresolved" for row in materialized)
    activation64 = records[64]
    assert activation64["branch"] == "relative_inexact"
    assert activation64["formal_grid_application_passed"] is True
    assert float(activation64["qhat"]) > 4.0 * float(activation64["eta"])


def test_formal_fixed_grid_rejects_off_grid_resume_state() -> None:
    adjacency, _ = make_connected_rgg(12, 1132)
    edge = np.argwhere(np.triu(adjacency, k=1) > 0.0)[0]
    left, right = (int(edge[0]), int(edge[1]))
    adjacency[left, right] = np.nextafter(adjacency[left, right], np.inf)
    adjacency[right, left] = adjacency[left, right]
    objective = OBJECTIVES["variance"]
    state = MomentGossipState.from_graph(adjacency, objective.gossip_rows, seed=33)
    with pytest.raises(ValueError, match="not exactly on the formal grid"):
        Tier1Solver(
            adjacency,
            GossipController(state),
            Tier1Config(
                objective=objective,
                step_policy="feasible_prox",
                certificate_policy="post_armijo",
                formal_weight_quantum=2.0**-41,
            ),
        )


def test_formal_fixed_grid_rejects_global_unit_overflow() -> None:
    adjacency = np.array(
        [[0.0, 2048.0, 0.0], [2048.0, 0.0, 2048.0], [0.0, 2048.0, 0.0]]
    )
    objective = OBJECTIVES["variance"]
    state = MomentGossipState.from_graph(adjacency, objective.gossip_rows, seed=34)
    with pytest.raises(ValueError, match=r"0 < U < 2\^53"):
        Tier1Solver(
            adjacency,
            GossipController(state),
            Tier1Config(
                objective=objective,
                step_policy="feasible_prox",
                certificate_policy="post_armijo",
                formal_weight_quantum=2.0**-41,
            ),
        )


def test_formal_weight_grid_policy_is_unambiguous() -> None:
    adjacency, _ = make_connected_rgg(12, 1133)
    objective = OBJECTIVES["variance"]
    state = MomentGossipState.from_graph(adjacency, objective.gossip_rows, seed=35)
    with pytest.raises(ValueError, match="not both"):
        Tier1Solver(
            adjacency,
            GossipController(state),
            Tier1Config(
                objective=objective,
                step_policy="feasible_prox",
                certificate_policy="post_armijo",
                formal_weight_quantum=2.0**-41,
                formal_weight_grid_bits=50,
            ),
        )


def test_joint_backtracking_does_not_call_formal_projection_or_edge_delta_path(
    post_armijo_precision_fixture: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = post_armijo_precision_fixture
    configuration = Tier1Config(
        objective=fixture["objective"],
        step_policy="feasible_prox",
        certificate_policy="joint_backtracking",
    )
    baseline = worker_candidate(
        np.asarray(fixture["adjacency"]),
        int(fixture["center"]),
        np.asarray(fixture["truth"]),
        0.0,
        configuration,
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("formal-only numerical path was called")

    monkeypatch.setattr(solver_module, "stable_feasible_prox", forbidden)
    monkeypatch.setattr(
        solver_module, "stable_local_moment_change_from_edge_delta", forbidden
    )
    replay = worker_candidate(
        np.asarray(fixture["adjacency"]),
        int(fixture["center"]),
        np.asarray(fixture["truth"]),
        0.0,
        configuration,
    )
    assert replay["accepted"] == baseline["accepted"]
    assert replay["reject_reason"] == baseline["reject_reason"]
    assert replay["alpha"] == baseline["alpha"]
    assert np.array_equal(replay["candidate_delta"], baseline["candidate_delta"])
    assert np.array_equal(replay["candidate_Delta"], baseline["candidate_Delta"])


def test_stable_moment_change_only_forces_degree_one_for_budget_updates() -> None:
    adjacency, _ = make_connected_rgg(10, 1121)
    support = np.arange(len(adjacency))
    edges = [(int(left), int(right)) for left, right in edge_index(adjacency)]
    updated = apply_delta(adjacency, [edges[0]], np.array([0.01]))
    unconstrained = stable_local_moment_change(
        adjacency, updated, support, 2, budget_preserving=False
    )
    declared_budget = stable_local_moment_change(
        adjacency, updated, support, 2, budget_preserving=True
    )
    assert unconstrained[0] == 0.0
    assert unconstrained[1] == pytest.approx(0.02)
    assert declared_budget[1] == 0.0


@pytest.mark.parametrize("solver_class", [Tier1Solver, Tier1ParallelSolver])
def test_post_armijo_policy_rejects_incompatible_configuration(
    solver_class: type[Tier1Solver | Tier1ParallelSolver],
) -> None:
    adjacency, _ = make_connected_rgg(10, 1118)
    objective = OBJECTIVES["variance"]
    state = MomentGossipState.from_graph(adjacency, objective.gossip_rows, seed=19)
    with pytest.raises(ValueError, match="requires feasible_prox"):
        solver_class(
            adjacency,
            GossipController(state),
            Tier1Config(
                objective=objective,
                step_policy="legacy_tangent",
                certificate_policy="post_armijo",
            ),
        )
    with pytest.raises(ValueError, match="0 < decrease_c < c1 < 1"):
        solver_class(
            adjacency,
            GossipController(state),
            Tier1Config(
                objective=objective,
                certificate_policy="post_armijo",
                certificate_decrease_c=0.25,
            ),
        )


@pytest.mark.parametrize("solver_class", [Tier1Solver, Tier1ParallelSolver])
def test_solver_constructors_reject_negative_fixed_acceptance_margin(
    solver_class: type[Tier1Solver | Tier1ParallelSolver],
) -> None:
    adjacency, _ = make_connected_rgg(10, 1128)
    objective = OBJECTIVES["variance"]
    state = MomentGossipState.from_graph(adjacency, objective.gossip_rows, seed=44)
    with pytest.raises(ValueError, match="fixed acceptance margin"):
        solver_class(
            adjacency,
            GossipController(state),
            Tier1Config(objective=objective, fixed_acceptance_margin=-1e-12),
        )


@pytest.mark.parametrize(
    "grid_options",
    [
        {"formal_weight_quantum": 2.0**-41},
        {"formal_weight_grid_bits": 50},
    ],
)
def test_parallel_solver_rejects_unaudited_formal_weight_grid(
    grid_options: dict[str, float | int],
) -> None:
    adjacency, _ = make_connected_rgg(10, 1129)
    objective = OBJECTIVES["variance"]
    state = MomentGossipState.from_graph(adjacency, objective.gossip_rows, seed=45)
    with pytest.raises(ValueError, match="does not support formal weight grids"):
        Tier1ParallelSolver(
            adjacency,
            GossipController(state),
            Tier1Config(
                objective=objective,
                certificate_policy="post_armijo",
                **grid_options,
            ),
        )


@pytest.mark.parametrize("solver_class", [Tier1Solver, Tier1ParallelSolver])
@pytest.mark.parametrize("beta", [0.0, 1.0, -0.5, np.nan, np.inf])
def test_solver_constructors_reject_invalid_line_search_beta(
    solver_class: type[Tier1Solver | Tier1ParallelSolver], beta: float
) -> None:
    adjacency, _ = make_connected_rgg(10, 1125)
    objective = OBJECTIVES["variance"]
    state = MomentGossipState.from_graph(adjacency, objective.gossip_rows, seed=41)
    with pytest.raises(ValueError, match="0 < beta < 1"):
        solver_class(
            adjacency,
            GossipController(state),
            Tier1Config(objective=objective, beta=beta),
        )


@pytest.mark.parametrize("solver_class", [Tier1Solver, Tier1ParallelSolver])
@pytest.mark.parametrize("alpha_max", [0.0, -1.0, np.nan, np.inf])
def test_solver_constructors_reject_invalid_alpha_max(
    solver_class: type[Tier1Solver | Tier1ParallelSolver], alpha_max: float
) -> None:
    adjacency, _ = make_connected_rgg(10, 1126)
    objective = OBJECTIVES["variance"]
    state = MomentGossipState.from_graph(adjacency, objective.gossip_rows, seed=42)
    with pytest.raises(ValueError, match="alpha_max must be finite and positive"):
        solver_class(
            adjacency,
            GossipController(state),
            Tier1Config(objective=objective, alpha_max=alpha_max),
        )


def test_formal_parallel_commits_certified_candidate_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adjacency, _ = make_connected_rgg(10, 1127)
    objective = OBJECTIVES["variance"]
    state = MomentGossipState.from_graph(adjacency, objective.gossip_rows, seed=43)
    solver = Tier1ParallelSolver(
        adjacency,
        GossipController(state),
        Tier1Config(
            objective=objective,
            gossip_mode="configured",
            configured_eps_l2=0.0,
            certificate_policy="post_armijo",
            step_policy="feasible_prox",
            test_mode=True,
        ),
    )
    edges = [tuple(edge) for edge in edge_index(adjacency)[:2]]
    weights = np.array([adjacency[left, right] for left, right in edges])
    candidate_weights = weights + np.array([0.125, -0.125])
    expected = apply_edge_weights(adjacency, edges, candidate_weights)
    truth_before = moments_from_laplacian(
        np.diag(adjacency.sum(axis=1)) - adjacency, objective.degree
    )
    truth_after = moments_from_laplacian(
        np.diag(expected.sum(axis=1)) - expected, objective.degree
    )
    Delta = truth_after - truth_before

    def certified_candidate(*args, **kwargs):
        return {
            "accepted": True,
            "reject_reason": "",
            "center": int(args[1]),
            "edges": edges,
            "delta": np.zeros(len(edges)),
            "Delta": Delta,
            "candidate_edge_weights": candidate_weights,
            "backtracks": 0,
        }

    monkeypatch.setattr(solver_module, "worker_candidate", certified_candidate)
    record = solver.step_batch([0], sweep=0, batch=0)
    committed = np.array([solver.adjacency[left, right] for left, right in edges])
    assert np.array_equal(committed, candidate_weights)
    assert np.array_equal(solver.adjacency, expected)
    assert record["moment_additivity_residual"] == pytest.approx(0.0, abs=1e-10)


def test_fixed_q_post_armijo_numerical_limit_is_stationary_no_update() -> None:
    adjacency, _ = make_connected_rgg(10, 1119)
    objective = OBJECTIVES["degree4"]
    truth = moments_from_laplacian(
        np.diag(adjacency.sum(axis=1)) - adjacency, objective.degree
    )
    estimate = objective.assemble_estimate(
        len(adjacency), adjacency.sum(), truth[np.array(objective.gossip_rows)]
    )
    result = worker_candidate(
        adjacency,
        0,
        estimate,
        0.0,
        Tier1Config(
            objective=objective,
            tau=0.0,
            step_policy="feasible_prox",
            certificate_policy="post_armijo",
            formal_weight_quantum=2.0**-41,
        ),
    )
    assert result["reject_reason"] == "numerically_stationary"
    assert result["branch"] == "numerically_stationary"
    assert result["state_change_committed"] is False
    assert float(result["qhat"]) <= 4.0 * float(result["eta"])
    assert result["line_search_trials"] > 1
    assert float(result["initial_candidate_mapping_norm"]) > 0.0


def test_adaptive_epoch_communication_covers_every_flooding_check() -> None:
    adjacency, _ = make_connected_rgg(10, 1120)
    objective = OBJECTIVES["degree4"]
    state = MomentGossipState.from_graph(adjacency, objective.gossip_rows, seed=21)
    edge_count = len(edge_index(adjacency))
    stats = CommunicationStats()
    solver = Tier1Solver(
        adjacency,
        GossipController(state, stats),
        Tier1Config(
            objective=objective,
            step_policy="feasible_prox",
            certificate_policy="post_armijo",
            target_rel_eps=0.0,
            max_pairwise_events=3 * edge_count,
            test_mode=True,
        ),
    )
    record = solver.step(0)
    assert record["pairwise_events_epoch"] == 3 * edge_count
    assert record["envelope_rounds_final_flood"] == len(adjacency) - 1
    assert record["envelope_rounds_epoch"] == 3 * (len(adjacency) - 1)
    assert record["neighbor_messages_epoch"] == (
        2 * record["pairwise_events_epoch"]
        + 2 * edge_count * record["envelope_rounds_epoch"]
    )
    assert record["scalar_transmissions_epoch"] == (
        2 * len(objective.gossip_rows) * record["pairwise_events_epoch"]
        + 4 * len(objective.gossip_rows) * edge_count * record["envelope_rounds_epoch"]
    )
