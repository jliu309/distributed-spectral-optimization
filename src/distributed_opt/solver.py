"""Candidate construction and decentralized spectral optimization."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Self

import numpy as np

from .gossip import (
    CommunicationStats,
    EnvelopeCertificate,
    GossipController,
    MomentGossipState,
)
from .graph import (
    apply_delta,
    apply_edge_weights,
    core_and_support,
    induced_laplacian,
    local_moment_jacobian,
    model_value,
    moment_change,
    moments,
    moments_from_laplacian,
    project_budget,
    stable_local_moment_change_from_edge_delta,
)
from .objectives import OBJECTIVES, ObjectiveSpec
from .projection import (
    _ceil_grid_units,
    _exact_grid_units,
    _power_of_two_exponent,
    feasible_prox,
    stable_feasible_prox,
)

FORMAL_PROX_RELATIVE_GAMMA = 4.0

_FORMAL_PROX_TRIAL_FIELDS = (
    "formal_weight_quantum",
    "formal_weight_grid_bits",
    "formal_weight_grid_total_units",
    "formal_weight_grid_source",
    "requested_weight_floor",
    "formal_grid_floor",
    "prox_exact_budget_passed",
    "prox_exact_application_passed",
    "prox_exact_floor_passed",
    "prox_exact_materialization_noop_fallback",
    "prox_exact_budget_incumbent_fallback",
    "prox_exact_grid_used",
    "prox_exact_grid_quantum",
    "prox_exact_grid_adjustments",
    "prox_exact_grid_attempts",
    "formal_grid_application_passed",
    "formal_grid_local_budget_passed",
    "prox_normal_cone_residual_upper",
    "prox_normal_cone_residual_estimate",
    "prox_normal_cone_roundoff_upper",
    "prox_projection_distance_upper",
    "rho",
    "eta",
    "qhat",
    "zeta",
    "G_upper",
    "branch",
    "formal_prox_gamma",
    "prox_relative_vi_bound",
    "candidate_mapping_norm",
    "candidate_state_changed",
)


def _formal_prox_trial_snapshot(
    result: dict[str, object], *, trial: int, alpha: float
) -> dict[str, object]:
    """Freeze one finite-precision prox decision before another backtrack."""
    return {
        "trial": trial,
        "alpha": alpha,
        **{field: result.get(field) for field in _FORMAL_PROX_TRIAL_FIELDS},
        "decision": "",
        "accepted": False,
        "reject_reason": "",
        "state_change_committed": False,
        "true_objective_change": None,
    }


@dataclass
class Tier1Config:
    """Solver parameters for local spectral updates.

    The examples explicitly select post_armijo, which tests the error bound
    once after backtracking. The joint_backtracking policy also backtracks on
    certificate failure. Use a positive power-of-two formal_weight_quantum
    with post_armijo for fixed-grid accounting in the sequential solver.
    """

    objective: ObjectiveSpec = field(default_factory=lambda: OBJECTIVES["degree4"])
    c1: float = 0.25
    beta: float = 0.5
    alpha_max: float = 1.0
    alpha_window_ratio: float = 1e-9
    tau: float = 1e6
    eps_absolute: float = 0.0
    envelope_multiplier: float = 1.0
    weight_floor: float = 0.10
    line_search: Literal["scaled", "legacy_fixed"] = "scaled"
    sequential_trust: Literal["active_rows", "legacy_full"] = "active_rows"
    step_policy: Literal["feasible_prox", "legacy_tangent"] = "feasible_prox"
    certificate_policy: Literal["joint_backtracking", "post_armijo"] = (
        "joint_backtracking"
    )
    certificate_decrease_c: float = 0.125
    fixed_acceptance_margin: float = 0.0
    gossip_mode: Literal["adaptive", "fixed", "configured"] = "adaptive"
    target_rel_eps: float = 1e-3
    max_pairwise_events: int | None = 30_000
    fixed_pairwise_events: int = 0
    configured_eps_l2: float | None = None
    test_mode: bool = False
    harmful_tolerance: float = 1e-9
    formal_weight_quantum: float | None = None
    formal_weight_grid_bits: int | None = None

    @property
    def C(self) -> np.ndarray:
        return self.objective.C

    @property
    def degree(self) -> int:
        return self.objective.degree


def _validate_line_search_parameters(config: Tier1Config) -> None:
    if config.certificate_policy not in ("joint_backtracking", "post_armijo"):
        raise ValueError("unknown certificate policy")
    if not math.isfinite(config.beta) or not 0.0 < config.beta < 1.0:
        raise ValueError("line-search beta must satisfy 0 < beta < 1")
    if not math.isfinite(config.alpha_max) or config.alpha_max <= 0.0:
        raise ValueError("line-search alpha_max must be finite and positive")


@dataclass(frozen=True)
class _FormalWeightGridContract:
    quantum: float
    total_units: int
    requested_floor: float
    effective_floor: float
    source: str
    derived_bits: int | None


def _formal_weight_grid_contract(
    adjacency: np.ndarray, config: Tier1Config
) -> _FormalWeightGridContract | None:
    """Validate and freeze the integer lattice used by the formal T1 path."""
    explicit = config.formal_weight_quantum
    bits = config.formal_weight_grid_bits
    if explicit is not None and bits is not None:
        raise ValueError(
            "set formal_weight_quantum or formal_weight_grid_bits, not both"
        )
    if explicit is None and bits is None:
        return None
    if config.certificate_policy != "post_armijo":
        raise ValueError("formal weight grids are defined only for post-Armijo T1")

    adjacency = np.asarray(adjacency, dtype=float)
    upper = adjacency[np.triu_indices(len(adjacency), k=1)]
    edge_weights = upper[upper != 0.0]
    if edge_weights.size == 0 or np.any(edge_weights < 0.0):
        raise ValueError("formal weight grid requires positive graph edges")
    weight_budget = math.fsum(float(value) for value in edge_weights)
    if explicit is not None:
        quantum = float(explicit)
        source = "explicit_quantum"
        derived_bits = None
    else:
        if isinstance(bits, bool) or not isinstance(bits, int) or not 1 <= bits <= 52:
            raise ValueError("formal_weight_grid_bits must be an integer in [1, 52]")
        significand, exponent = math.frexp(weight_budget)
        ceil_log2_budget = exponent - 1 if significand == 0.5 else exponent
        quantum = math.ldexp(1.0, ceil_log2_budget - bits)
        source = "derived_bits"
        derived_bits = bits
    quantum_exponent = _power_of_two_exponent(quantum)
    if quantum_exponent is None:
        raise ValueError("formal_weight_quantum must be a positive power of two")

    units = _exact_grid_units(edge_weights, quantum)
    if units is None:
        raise ValueError("initial edge weights are not exactly on the formal grid")
    total_units = sum(int(value) for value in units)
    if total_units <= 0 or total_units >= 2**53:
        raise ValueError("formal grid total units must satisfy 0 < U < 2^53")
    reconstructed_budget = math.ldexp(float(total_units), quantum_exponent)
    if reconstructed_budget != weight_budget:
        raise ValueError("formal grid budget does not reconstruct exactly")

    requested_floor = float(config.weight_floor)
    floor_units = _ceil_grid_units(requested_floor, quantum)
    if abs(floor_units) >= 2**53:
        raise ValueError("formal grid floor exceeds the exact integer-unit range")
    effective_floor = math.ldexp(float(floor_units), quantum_exponent)
    if (
        effective_floor < requested_floor
        or effective_floor - requested_floor >= quantum
    ):
        raise ValueError("formal grid floor rounding is inconsistent")
    if np.any(edge_weights < effective_floor):
        raise ValueError("initial edge weights violate the formal grid floor")
    return _FormalWeightGridContract(
        quantum=quantum,
        total_units=total_units,
        requested_floor=requested_floor,
        effective_floor=effective_floor,
        source=source,
        derived_bits=derived_bits,
    )


def active_trust_norm(
    Delta: np.ndarray,
    objective: ObjectiveSpec,
    k_parallel: int,
    sequential_policy: Literal["active_rows", "legacy_full"] = "active_rows",
) -> float:
    """Sequential trust is structural; parallel trust remains full-moment."""
    if k_parallel > 1 or sequential_policy == "legacy_full":
        return float(np.linalg.norm(Delta))
    if sequential_policy != "active_rows":
        raise ValueError(f"unknown sequential trust policy: {sequential_policy}")
    rows = objective.active_rows
    if not rows:
        return 0.0
    return float(np.linalg.norm(Delta[np.array(rows, dtype=int)]))


def robust_margin(
    Delta: np.ndarray,
    objective: ObjectiveSpec,
    eps_l2: float,
    *,
    k_parallel: int,
    tau: float,
) -> tuple[float, float, float]:
    """Return gossip, parallel cross-term, and total certificate margins."""
    coefficient = objective.symmetric_coupling @ Delta
    rows = objective.gossip_rows
    gossip_norm = (
        float(np.linalg.norm(coefficient[np.array(rows, dtype=int)])) if rows else 0.0
    )
    gossip_margin = gossip_norm * float(eps_l2)
    cross_margin = (k_parallel - 1) * float(np.linalg.norm(objective.C, 2)) * tau**2
    return gossip_margin, cross_margin, gossip_margin + cross_margin


def worker_candidate(
    adjacency: np.ndarray,
    center: int,
    estimate: np.ndarray,
    eps_envelope: float,
    config: Tier1Config,
    *,
    k_parallel: int = 1,
    truth_for_test: np.ndarray | None = None,
    formal_weight_quantum: float | None = None,
    formal_weight_grid_total_units: int | None = None,
    formal_weight_grid_source: str | None = None,
) -> dict[str, object]:
    """Build and certify one local candidate without mutating global state."""
    objective = config.objective
    C = objective.C
    S = objective.symmetric_coupling
    core, support, edges = core_and_support(adjacency, center, objective.degree)
    if formal_weight_quantum is None:
        formal_weight_quantum = config.formal_weight_quantum
    elif config.formal_weight_quantum is not None and float(
        config.formal_weight_quantum
    ) != float(formal_weight_quantum):
        raise ValueError("worker and config formal weight quantums disagree")
    requested_floor = config.weight_floor
    if formal_weight_quantum is not None:
        exponent = _power_of_two_exponent(float(formal_weight_quantum))
        if exponent is None:
            raise ValueError("formal_weight_quantum must be a positive power of two")
        floor_units = _ceil_grid_units(requested_floor, formal_weight_quantum)
        effective_floor = math.ldexp(float(floor_units), exponent)
        if formal_weight_grid_source is None:
            formal_weight_grid_source = "explicit_quantum"
    else:
        effective_floor = requested_floor
    fixed_grid_contract = formal_weight_quantum is not None
    formal_prox_trials: list[dict[str, object]] = []
    result: dict[str, object] = {
        "center": int(center),
        "core_edges": len(edges),
        "support_nodes": len(support),
        "accepted": False,
        "state_change_committed": False,
        "reject_reason": "",
        "alpha_start": 0.0,
        "alpha_stop": 0.0,
        "alpha": 0.0,
        "norm_Pg": 0.0,
        "eps_envelope": float(eps_envelope),
        "eps_used": max(
            config.envelope_multiplier * float(eps_envelope), config.eps_absolute
        ),
        "eps_clamped": bool(
            config.eps_absolute > config.envelope_multiplier * eps_envelope
        ),
        "k_parallel": k_parallel,
        "trust_policy": ("full" if k_parallel > 1 else config.sequential_trust),
        "step_policy": config.step_policy,
        "certificate_policy": config.certificate_policy,
        "certificate_decrease_c": config.certificate_decrease_c,
        "fixed_acceptance_margin": config.fixed_acceptance_margin,
        "line_search": config.line_search,
        "line_search_trials": 0,
        "backtracks": 0,
        "formal_weight_quantum": formal_weight_quantum,
        "formal_weight_grid_bits": config.formal_weight_grid_bits,
        "formal_weight_grid_total_units": formal_weight_grid_total_units,
        "formal_weight_grid_source": formal_weight_grid_source,
        "requested_weight_floor": requested_floor,
        "formal_grid_floor": (
            effective_floor if formal_weight_quantum is not None else None
        ),
        "formal_prox_trials": formal_prox_trials,
    }
    if not edges:
        result["reject_reason"] = "no_core_edges"
        return result

    jacobian = local_moment_jacobian(adjacency, support, edges, objective.degree)
    gradient = jacobian @ S[1:, :] @ estimate
    projected_gradient = project_budget(gradient)
    norm_squared = float(projected_gradient @ projected_gradient)
    norm_gradient = float(np.sqrt(norm_squared))
    result["norm_Pg"] = norm_gradient
    if norm_squared <= np.finfo(float).eps:
        result["reject_reason"] = "zero_projected_gradient"
        return result

    if config.line_search == "scaled":
        alpha_start = min(config.alpha_max, 1.0 / max(norm_gradient, 1e-30))
    elif config.line_search == "legacy_fixed":
        alpha_start = config.alpha_max
    else:
        raise ValueError(f"unknown line search: {config.line_search}")
    post_armijo_search = config.certificate_policy == "post_armijo"
    alpha_stop = None if post_armijo_search else alpha_start * config.alpha_window_ratio
    result["alpha_start"] = alpha_start
    result["alpha_stop"] = alpha_stop
    result["line_search_unbounded"] = post_armijo_search

    weights = np.array([adjacency[left, right] for left, right in edges])
    result["weight_floor"] = config.weight_floor
    result["effective_weight_floor"] = effective_floor
    before_laplacian = induced_laplacian(adjacency, support)
    before_moments = moments_from_laplacian(before_laplacian, objective.degree)
    alpha = alpha_start
    last_reason = "backtrack_exhausted"
    while post_armijo_search or alpha >= float(alpha_stop):
        formal_prox_trial: dict[str, object] | None = None
        if alpha <= 0.0 or not np.isfinite(alpha):
            if post_armijo_search:
                result.update(alpha=alpha, reject_reason="candidate_search_exhausted")
                return result
            raise FloatingPointError("line search exhausted floating-point step sizes")
        result["line_search_trials"] = int(result["line_search_trials"]) + 1
        result["backtracks"] = int(result["line_search_trials"]) - 1
        proposed = -alpha * projected_gradient
        if config.step_policy == "feasible_prox":
            if post_armijo_search:
                try:
                    prox = stable_feasible_prox(
                        weights,
                        proposed,
                        effective_floor,
                        exact_contract=fixed_grid_contract,
                        formal_weight_quantum=formal_weight_quantum,
                    )
                except (FloatingPointError, ValueError) as error:
                    result.update(
                        alpha=alpha,
                        reject_reason="candidate_projection_inconsistent",
                        state_change_committed=False,
                        candidate_consistency_detail=str(error),
                    )
                    if fixed_grid_contract:
                        result.update(
                            rho=None,
                            eta=None,
                            qhat=None,
                            zeta=None,
                            G_upper=None,
                            branch="unresolved",
                            formal_prox_gamma=FORMAL_PROX_RELATIVE_GAMMA,
                        )
                    return result
                delta = prox.delta
                result.update(
                    prox_intended_budget_residual=(prox.intended_budget_residual),
                    prox_applied_budget_residual=prox.applied_budget_residual,
                    intended_applied_delta_residual=(
                        prox.intended_applied_delta_residual
                    ),
                    prox_application_delta_residual=(prox.application_delta_residual),
                    prox_floor_residual=prox.floor_residual,
                    prox_correction_iterations=prox.correction_iterations,
                    prox_materialization_residual=(prox.materialization_residual),
                    prox_materialization_tolerance=(prox.materialization_tolerance),
                    prox_materialization_passed=prox.materialization_passed,
                    prox_kkt_residual=prox.prox_kkt_residual,
                    prox_kkt_tolerance=prox.prox_kkt_tolerance,
                    prox_kkt_passed=prox.prox_kkt_passed,
                    projection_vi_residual=prox.projection_vi_residual,
                    projection_vi_tolerance=prox.projection_vi_tolerance,
                    projection_vi_passed=prox.projection_vi_passed,
                    prox_exact_budget_passed=prox.exact_budget_passed,
                    prox_exact_application_passed=(prox.exact_application_passed),
                    prox_exact_floor_passed=prox.exact_floor_passed,
                    prox_normal_cone_residual_upper=(prox.normal_cone_residual_upper),
                    prox_normal_cone_residual_estimate=(
                        prox.normal_cone_residual_estimate
                    ),
                    prox_normal_cone_roundoff_upper=(prox.normal_cone_roundoff_upper),
                    prox_projection_distance_upper=(prox.projection_distance_upper),
                    prox_exact_materialization_noop_fallback=(
                        prox.exact_materialization_noop_fallback
                    ),
                    prox_exact_budget_incumbent_fallback=(
                        prox.exact_materialization_noop_fallback
                    ),
                    prox_exact_grid_used=prox.exact_grid_used,
                    prox_exact_grid_quantum=prox.exact_grid_quantum,
                    prox_exact_grid_adjustments=prox.exact_grid_adjustments,
                    prox_exact_grid_attempts=prox.exact_grid_attempts,
                    formal_grid_application_passed=(
                        None
                        if formal_weight_quantum is None
                        else bool(
                            prox.exact_application_passed
                            and prox.exact_grid_used
                            and prox.exact_grid_quantum == formal_weight_quantum
                        )
                    ),
                    formal_grid_local_budget_passed=(
                        None
                        if formal_weight_quantum is None
                        else bool(prox.exact_budget_passed)
                    ),
                )
                if fixed_grid_contract and (
                    not prox.exact_budget_passed
                    or not prox.exact_application_passed
                    or not prox.exact_floor_passed
                    or prox.exact_materialization_noop_fallback
                    or not math.isfinite(prox.normal_cone_residual_upper)
                    or not prox.exact_grid_used
                    or prox.exact_grid_quantum != formal_weight_quantum
                ):
                    unresolved_qhat = float(np.linalg.norm(delta)) / alpha
                    finite_rho = (
                        float(prox.normal_cone_residual_upper)
                        if math.isfinite(prox.normal_cone_residual_upper)
                        else None
                    )
                    failed_checks = []
                    if not prox.exact_budget_passed:
                        failed_checks.append("exact_budget")
                    if not prox.exact_application_passed:
                        failed_checks.append("exact_application")
                    if not prox.exact_floor_passed:
                        failed_checks.append("exact_floor")
                    if prox.exact_materialization_noop_fallback:
                        failed_checks.append("exact_budget_incumbent_fallback")
                    if not math.isfinite(prox.normal_cone_residual_upper):
                        failed_checks.append("normal_cone_residual")
                    if formal_weight_quantum is not None and (
                        not prox.exact_grid_used
                        or prox.exact_grid_quantum != formal_weight_quantum
                    ):
                        failed_checks.append("fixed_grid_quantum")
                    unresolved_eta = (
                        finite_rho / alpha if finite_rho is not None else None
                    )
                    result.update(
                        alpha=alpha,
                        reject_reason="candidate_projection_inconsistent",
                        rho=finite_rho,
                        eta=unresolved_eta,
                        qhat=unresolved_qhat,
                        zeta=None,
                        G_upper=(
                            unresolved_qhat + unresolved_eta
                            if unresolved_eta is not None
                            else None
                        ),
                        branch="unresolved",
                        formal_prox_gamma=FORMAL_PROX_RELATIVE_GAMMA,
                        state_change_committed=False,
                        candidate_consistency_detail=(
                            "failed exact feasible-prox audit: "
                            + ",".join(failed_checks)
                        ),
                    )
                    return result
                if not fixed_grid_contract and (
                    not prox.materialization_passed
                    or not prox.prox_kkt_passed
                    or not prox.projection_vi_passed
                ):
                    failed_checks = []
                    if not prox.materialization_passed:
                        failed_checks.append("prox_materialization")
                    if not prox.prox_kkt_passed:
                        failed_checks.append("prox_kkt")
                    if not prox.projection_vi_passed:
                        failed_checks.append("projection_vi")
                    result.update(
                        alpha=alpha,
                        reject_reason="candidate_projection_inconsistent",
                        state_change_committed=False,
                        candidate_consistency_detail=(
                            "failed materialized prox optimality: "
                            + ",".join(failed_checks)
                        ),
                    )
                    return result
            else:
                delta = feasible_prox(weights, proposed, effective_floor)
            delta_norm = float(np.linalg.norm(delta))
            mapping_zero_tolerance = (
                64.0 * np.finfo(float).eps * max(norm_gradient, 1.0)
            )
            first_trial = int(result["line_search_trials"]) == 1
            if (
                post_armijo_search
                and not fixed_grid_contract
                and delta_norm <= np.finfo(float).eps
            ):
                candidate_mapping_norm = delta_norm / alpha
                result["candidate_mapping_norm"] = candidate_mapping_norm
                if first_trial:
                    result["initial_candidate_mapping_norm"] = candidate_mapping_norm
                genuine_zero_mapping = (
                    first_trial and candidate_mapping_norm <= mapping_zero_tolerance
                )
                result.update(
                    alpha=alpha,
                    reject_reason=(
                        "zero_feasible_step"
                        if genuine_zero_mapping
                        else "candidate_search_exhausted"
                    ),
                    state_change_committed=False,
                )
                return result
            candidate_mapping_norm = delta_norm / alpha
            result["candidate_mapping_norm"] = candidate_mapping_norm
            if first_trial:
                result["initial_candidate_mapping_norm"] = candidate_mapping_norm
            if (
                post_armijo_search
                and not fixed_grid_contract
                and candidate_mapping_norm <= mapping_zero_tolerance
            ):
                result.update(
                    alpha=alpha,
                    reject_reason="candidate_search_exhausted",
                    state_change_committed=False,
                )
                return result
            if post_armijo_search and fixed_grid_contract:
                rho = float(prox.normal_cone_residual_upper)
                eta = rho / alpha
                qhat = candidate_mapping_norm
                zeta = rho / delta_norm if delta_norm > 0.0 else None
                mapping_upper = qhat + eta
                branch = (
                    "relative_inexact"
                    if qhat > FORMAL_PROX_RELATIVE_GAMMA * eta
                    else "numerically_stationary"
                )
                result.update(
                    rho=rho,
                    eta=eta,
                    qhat=qhat,
                    zeta=zeta,
                    G_upper=mapping_upper,
                    branch=branch,
                    formal_prox_gamma=FORMAL_PROX_RELATIVE_GAMMA,
                    prox_relative_vi_bound=rho * delta_norm,
                    candidate_state_changed=bool(
                        not np.array_equal(prox.candidate_weights, weights)
                    ),
                )
                formal_prox_trial = _formal_prox_trial_snapshot(
                    result,
                    trial=int(result["line_search_trials"]),
                    alpha=alpha,
                )
                formal_prox_trials.append(formal_prox_trial)
                if branch == "numerically_stationary":
                    result.update(
                        alpha=alpha,
                        accepted=False,
                        reject_reason="numerically_stationary",
                        state_change_committed=False,
                    )
                    formal_prox_trial.update(
                        decision="numerically_stationary",
                        reject_reason="numerically_stationary",
                    )
                    return result
            if not post_armijo_search and delta_norm <= np.finfo(float).eps:
                last_reason = "zero_feasible_step"
                alpha *= config.beta
                continue
            armijo_rhs = config.c1 * float(projected_gradient @ delta)
        elif config.step_policy == "legacy_tangent":
            delta = proposed
            if np.any(weights + delta < effective_floor - 1e-15):
                last_reason = "infeasible"
                alpha *= config.beta
                continue
            armijo_rhs = -config.c1 * alpha * norm_squared
        else:
            raise ValueError(f"unknown step policy: {config.step_policy}")

        updated = (
            apply_edge_weights(adjacency, edges, prox.candidate_weights)
            if post_armijo_search
            else apply_delta(adjacency, edges, delta)
        )
        if post_armijo_search:
            applied_weights = np.array([updated[left, right] for left, right in edges])
            applied_delta = applied_weights - weights
            application_delta_residual = float(np.linalg.norm(applied_delta - delta))
            applied_budget_residual = abs(
                math.fsum(float(value) for value in applied_delta)
            )
            if fixed_grid_contract:
                application_tolerance = 0.0
                budget_tolerance = 0.0
                floor_tolerance = 0.0
            else:
                delta_scale = max(float(np.linalg.norm(delta)), np.finfo(float).tiny)
                budget_scale = max(
                    float(np.linalg.norm(delta, ord=1)), np.finfo(float).tiny
                )
                application_tolerance = 128.0 * np.finfo(float).eps * delta_scale
                budget_tolerance = 128.0 * np.finfo(float).eps * budget_scale
                floor_tolerance = (
                    128.0
                    * np.finfo(float).eps
                    * max(float(np.max(np.abs(weights))), abs(effective_floor), 1.0)
                )
            applied_floor_residual = max(
                effective_floor - float(np.min(applied_weights)), 0.0
            )
            applied_delta_exact_passed = bool(np.array_equal(applied_delta, delta))
            applied_budget_exact_passed = applied_budget_residual == 0.0
            applied_floor_exact_passed = applied_floor_residual == 0.0
            if not fixed_grid_contract:
                formal_grid_application_passed = None
                formal_grid_local_budget_passed = None
            else:
                incumbent_units = _exact_grid_units(weights, formal_weight_quantum)
                candidate_units = _exact_grid_units(
                    applied_weights, formal_weight_quantum
                )
                formal_grid_application_passed = bool(
                    incumbent_units is not None and candidate_units is not None
                )
                formal_grid_local_budget_passed = bool(
                    formal_grid_application_passed
                    and sum(int(value) for value in candidate_units)
                    == sum(int(value) for value in incumbent_units)
                )
            result.update(
                applied_delta_residual=application_delta_residual,
                applied_delta_tolerance=application_tolerance,
                applied_budget_residual=applied_budget_residual,
                applied_budget_tolerance=budget_tolerance,
                applied_floor_residual=applied_floor_residual,
                applied_floor_tolerance=floor_tolerance,
                applied_delta_exact_passed=applied_delta_exact_passed,
                applied_budget_exact_passed=applied_budget_exact_passed,
                applied_floor_exact_passed=applied_floor_exact_passed,
                formal_grid_application_passed=formal_grid_application_passed,
                formal_grid_local_budget_passed=formal_grid_local_budget_passed,
            )
            exact_application_failed = fixed_grid_contract and (
                not applied_delta_exact_passed
                or not applied_budget_exact_passed
                or not applied_floor_exact_passed
                or formal_grid_application_passed is False
                or formal_grid_local_budget_passed is False
            )
            strict_application_failed = not fixed_grid_contract and (
                application_delta_residual > application_tolerance
                or applied_budget_residual > budget_tolerance
                or applied_floor_residual > floor_tolerance
            )
            if exact_application_failed or strict_application_failed:
                result.update(
                    alpha=alpha,
                    reject_reason="candidate_application_inconsistent",
                )
                if formal_prox_trial is not None:
                    formal_prox_trial.update(
                        decision="candidate_application_inconsistent",
                        reject_reason="candidate_application_inconsistent",
                    )
                return result
            delta = applied_delta
            try:
                Delta = stable_local_moment_change_from_edge_delta(
                    adjacency,
                    support,
                    edges,
                    delta,
                    objective.degree,
                    before_laplacian=before_laplacian,
                    budget_preserving=True,
                )
            except ValueError as error:
                result.update(
                    alpha=alpha,
                    reject_reason="candidate_application_inconsistent",
                    candidate_consistency_detail=str(error),
                )
                if formal_prox_trial is not None:
                    formal_prox_trial.update(
                        decision="candidate_application_inconsistent",
                        reject_reason="candidate_application_inconsistent",
                    )
                return result
        else:
            Delta = moment_change(
                adjacency,
                updated,
                support,
                objective.degree,
                before_moments=before_moments,
            )
        trust_norm = active_trust_norm(
            Delta, objective, k_parallel, config.sequential_trust
        )
        if trust_norm > config.tau:
            result.update(alpha=alpha, trust_norm=trust_norm)
            if formal_prox_trial is not None:
                formal_prox_trial.update(
                    decision="trust_backtrack",
                    reject_reason="trust_region",
                    trust_norm=trust_norm,
                )
            last_reason = "trust_region"
            alpha *= config.beta
            continue

        value = model_value(Delta, estimate, C)
        eps_used = float(result["eps_used"])
        gossip_margin, cross_margin, total_margin = robust_margin(
            Delta,
            objective,
            eps_used,
            k_parallel=k_parallel,
            tau=config.tau,
        )
        armijo_passed = value <= armijo_rhs
        if post_armijo_search:
            if not armijo_passed:
                result.update(
                    alpha=alpha,
                    candidate_delta=delta,
                    candidate_Delta=Delta,
                    model_value=value,
                    armijo_rhs=armijo_rhs,
                    armijo_passed=False,
                    armijo_slack=armijo_rhs - value,
                    gossip_margin=gossip_margin,
                    cross_margin=cross_margin,
                    total_margin=total_margin,
                    trust_norm=trust_norm,
                    norm_Delta=float(np.linalg.norm(Delta)),
                )
                if formal_prox_trial is not None:
                    formal_prox_trial.update(
                        decision="armijo_backtrack",
                        reject_reason="armijo",
                        trust_norm=trust_norm,
                        armijo_passed=False,
                        armijo_slack=armijo_rhs - value,
                    )
                last_reason = "armijo"
                alpha *= config.beta
                continue
            result["certificate_checks"] = 1
            sufficient_decrease = (
                config.certificate_decrease_c * float(delta @ delta) / alpha
                + config.fixed_acceptance_margin
            )
            threshold = -sufficient_decrease - total_margin
            passed = value <= threshold
            certificate_slack = threshold - value
        else:
            threshold = armijo_rhs - total_margin
            passed = value <= threshold and armijo_passed
            certificate_slack = threshold - value
        actual_model_error = None
        candidate_true_change = None
        if config.test_mode and truth_for_test is not None:
            actual_model_error = float(Delta @ S @ (truth_for_test - estimate))
            candidate_true_change = float(
                Delta @ S @ truth_for_test + Delta @ C @ Delta
            )
        result.update(
            alpha=alpha,
            candidate_delta=delta,
            candidate_Delta=Delta,
            model_value=value,
            armijo_rhs=armijo_rhs,
            armijo_passed=armijo_passed,
            certificate_threshold=threshold,
            certificate_passed=value <= threshold,
            armijo_slack=armijo_rhs - value,
            certificate_slack=certificate_slack,
            gossip_margin=gossip_margin,
            cross_margin=cross_margin,
            total_margin=total_margin,
            certificate_decrease_margin=sufficient_decrease
            if post_armijo_search
            else None,
            trust_norm=trust_norm,
            norm_Delta=float(np.linalg.norm(Delta)),
            actual_model_error=actual_model_error,
            actual_model_error_abs=(
                abs(actual_model_error) if actual_model_error is not None else None
            ),
            candidate_true_change=candidate_true_change,
            margin_to_actual_error_ratio=(
                gossip_margin / abs(actual_model_error)
                if actual_model_error is not None and abs(actual_model_error) > 0.0
                else None
            ),
        )
        if formal_prox_trial is not None:
            formal_prox_trial.update(
                trust_norm=trust_norm,
                armijo_passed=armijo_passed,
                armijo_slack=armijo_rhs - value,
                certificate_slack=certificate_slack,
            )
        if passed:
            result.update(
                accepted=True,
                state_change_committed=True,
                alpha=alpha,
                delta=delta,
                Delta=Delta,
                edges=edges,
                support=support,
                core=core,
            )
            if post_armijo_search:
                result["candidate_edge_weights"] = applied_weights
            if config.test_mode and truth_for_test is not None:
                result["true_objective_change"] = candidate_true_change
            if formal_prox_trial is not None:
                formal_prox_trial.update(
                    decision="accepted",
                    accepted=True,
                    state_change_committed=True,
                    true_objective_change=result.get("true_objective_change"),
                    reject_reason="",
                )
            return result
        if post_armijo_search:
            result["reject_reason"] = "certificate"
            if formal_prox_trial is not None:
                formal_prox_trial.update(
                    decision="certificate_rejected",
                    reject_reason="certificate",
                )
            return result
        last_reason = "armijo" if value > armijo_rhs else "certificate"
        alpha *= config.beta

    result["reject_reason"] = last_reason
    return result


class Tier1Solver:
    """Sequential worker loop driven only by local state and certificates."""

    @classmethod
    def from_graph(
        cls, adjacency: np.ndarray, config: Tier1Config, *, seed: int = 0
    ) -> Self:
        """Initialize the gossip state from the graph used for optimization.

        The input is a symmetric weighted adjacency matrix. Zero entries
        represent absent edges. The seed controls pairwise averaging only.
        """
        graph = np.asarray(adjacency, dtype=float)
        if graph.ndim != 2 or graph.shape[0] != graph.shape[1] or len(graph) < 2:
            raise ValueError(
                "expected a square adjacency matrix with at least two nodes"
            )
        if not np.isfinite(graph).all() or not np.array_equal(graph, graph.T):
            raise ValueError("adjacency must be finite and symmetric")
        if np.any(np.diag(graph)):
            raise ValueError("self-loops are not supported")
        if not np.isfinite(config.weight_floor) or config.weight_floor <= 0:
            raise ValueError("weight_floor must be finite and positive")
        if np.any(graph[graph != 0] < config.weight_floor):
            raise ValueError("edge weights must meet the weight floor")
        if (
            not np.isfinite(config.envelope_multiplier)
            or config.envelope_multiplier < 1
        ):
            raise ValueError("envelope_multiplier must be finite and at least 1")
        state = MomentGossipState.from_graph(
            graph, config.objective.gossip_rows, seed=seed
        )
        return cls(graph, GossipController(state), config)

    def __init__(
        self,
        adjacency: np.ndarray,
        controller: GossipController,
        config: Tier1Config,
    ) -> None:
        _validate_line_search_parameters(config)
        self.adjacency = np.asarray(adjacency, dtype=float).copy()
        self.controller = controller
        self.config = config
        if controller.state.n != self.adjacency.shape[0]:
            raise ValueError("gossip and optimization graphs disagree")
        if controller.state.rows != config.objective.gossip_rows:
            raise ValueError("gossip state rows do not match objective coupling")
        if config.fixed_acceptance_margin < 0.0:
            raise ValueError("fixed acceptance margin must be nonnegative")
        if config.certificate_policy == "post_armijo":
            if config.step_policy != "feasible_prox":
                raise ValueError("post-Armijo certification requires feasible_prox")
            if not 0.0 < config.certificate_decrease_c < config.c1 < 1.0:
                raise ValueError(
                    "post-Armijo certification requires 0 < decrease_c < c1 < 1"
                )
        self.n = self.adjacency.shape[0]
        self._formal_weight_grid = _formal_weight_grid_contract(self.adjacency, config)
        self.formal_weight_quantum = (
            self._formal_weight_grid.quantum
            if self._formal_weight_grid is not None
            else None
        )
        self.formal_weight_grid_total_units = (
            self._formal_weight_grid.total_units
            if self._formal_weight_grid is not None
            else None
        )
        self.formal_weight_grid_initial_passed = (
            True if self._formal_weight_grid is not None else None
        )
        self.formal_weight_grid_source = (
            self._formal_weight_grid.source
            if self._formal_weight_grid is not None
            else None
        )
        self.formal_grid_floor = (
            self._formal_weight_grid.effective_floor
            if self._formal_weight_grid is not None
            else None
        )
        if self._formal_weight_grid is None:
            self.twice_weight_budget = float(self.adjacency.sum())
        else:
            exponent = _power_of_two_exponent(self._formal_weight_grid.quantum)
            assert exponent is not None
            self.twice_weight_budget = 2.0 * math.ldexp(
                float(self._formal_weight_grid.total_units), exponent
            )
        self.records: list[dict[str, object]] = []
        self._truth = (
            moments(self.adjacency, config.degree) if config.test_mode else None
        )

    @property
    def stats(self) -> CommunicationStats:
        return self.controller.stats

    def _certificate(self, center: int) -> EnvelopeCertificate:
        config = self.config
        return self.controller.certify(
            center,
            mode=config.gossip_mode,
            target_rel_eps=config.target_rel_eps,
            max_events=config.max_pairwise_events,
            fixed_events=config.fixed_pairwise_events,
            configured_eps_l2=config.configured_eps_l2,
        )

    def step(self, center: int) -> dict[str, object]:
        """Visit one center, record communication and apply a certified move."""
        if not 0 <= center < self.n:
            raise ValueError("center outside the graph")
        stats_before_certificate = self.stats.as_dict()
        certificate = self._certificate(center)
        stats_after_certificate = self.stats.as_dict()
        communication_epoch = {
            "pairwise_events_epoch": int(stats_after_certificate["pairwise_events"])
            - int(stats_before_certificate["pairwise_events"]),
            "neighbor_messages_epoch": int(stats_after_certificate["neighbor_messages"])
            - int(stats_before_certificate["neighbor_messages"]),
            "scalar_transmissions_epoch": int(
                stats_after_certificate["scalar_transmissions"]
            )
            - int(stats_before_certificate["scalar_transmissions"]),
            "envelope_rounds_epoch": int(stats_after_certificate["envelope_rounds"])
            - int(stats_before_certificate["envelope_rounds"]),
            "envelope_rounds_final_flood": certificate.protocol_rounds,
        }
        true_aggregate_error = None
        envelope_tightness = None
        if self._truth is not None:
            rows = np.array(self.config.objective.gossip_rows, dtype=int)
            truth = self._truth[rows]
            true_aggregate_error = float(
                np.linalg.norm(certificate.aggregate_estimate - truth)
            )
            if true_aggregate_error > 0.0:
                envelope_tightness = certificate.eps_l2 / true_aggregate_error
        estimate = self.config.objective.assemble_estimate(
            self.n, self.twice_weight_budget, certificate.aggregate_estimate
        )
        result = worker_candidate(
            self.adjacency,
            center,
            estimate,
            certificate.eps_l2,
            self.config,
            truth_for_test=self._truth,
            formal_weight_quantum=self.formal_weight_quantum,
            formal_weight_grid_total_units=self.formal_weight_grid_total_units,
            formal_weight_grid_source=(
                self._formal_weight_grid.source
                if self._formal_weight_grid is not None
                else None
            ),
        )
        result.update(
            gossip_mode=certificate.mode,
            gossip_conditional=certificate.conditional,
            gossip_capped=certificate.capped,
            **communication_epoch,
            envelope_eps_l2=certificate.eps_l2,
            envelope_relative_eps=certificate.relative_eps,
            coordinate_bounds=certificate.coordinate_bounds,
            true_aggregate_error_l2=true_aggregate_error,
            envelope_tightness=envelope_tightness,
            target_met=certificate.target_met,
        )
        accepted = bool(result["accepted"])
        self.stats.record_attempt(accepted)
        if accepted:
            Delta = np.asarray(result["Delta"])
            candidate_edge_weights = result.get("candidate_edge_weights")
            if candidate_edge_weights is None:
                self.adjacency = apply_delta(
                    self.adjacency, result["edges"], np.asarray(result["delta"])
                )
            else:
                self.adjacency = apply_edge_weights(
                    self.adjacency,
                    result["edges"],
                    np.asarray(candidate_edge_weights),
                )
            self.controller.state.inject_delta(center, Delta)
            self.stats.legacy_comm_rounds_proxy += 1
            if self._truth is not None:
                self._truth = self._truth + Delta
        result.update(self.stats.as_dict())
        self.records.append(result)
        return result

    def run(
        self,
        sweeps: int,
        *,
        seed: int = 0,
        selection: Literal["random", "round_robin"] = "random",
    ) -> list[dict[str, object]]:
        """Visit each center once per sweep and stop after a sweep with no updates."""
        rng = np.random.default_rng(seed)
        for _ in range(sweeps):
            order = np.arange(self.n)
            if selection == "random":
                rng.shuffle(order)
            elif selection != "round_robin":
                raise ValueError(f"unknown selection policy: {selection}")
            accepted_in_sweep = False
            for center in order:
                record = self.step(int(center))
                accepted_in_sweep = accepted_in_sweep or bool(record["accepted"])
            if not accepted_in_sweep:
                break
        return self.records


class Tier1ParallelSolver:
    """Conflict-free batches with shared decentralized certification."""

    def __init__(
        self,
        adjacency: np.ndarray,
        controller: GossipController,
        config: Tier1Config,
    ) -> None:
        _validate_line_search_parameters(config)
        if config.gossip_mode not in {"adaptive", "fixed", "configured"}:
            raise ValueError(
                "parallel solver requires adaptive, fixed, or configured gossip"
            )
        if config.fixed_acceptance_margin < 0.0:
            raise ValueError("fixed acceptance margin must be nonnegative")
        if (
            config.formal_weight_quantum is not None
            or config.formal_weight_grid_bits is not None
        ):
            raise ValueError(
                "parallel solver does not support formal weight grids; "
                "use the sequential Tier-1 solver"
            )
        if config.certificate_policy == "post_armijo":
            if config.step_policy != "feasible_prox":
                raise ValueError("post-Armijo certification requires feasible_prox")
            if not 0.0 < config.certificate_decrease_c < config.c1 < 1.0:
                raise ValueError(
                    "post-Armijo certification requires 0 < decrease_c < c1 < 1"
                )
        self.adjacency = np.asarray(adjacency, dtype=float).copy()
        self.controller = controller
        self.config = config
        self.n = len(self.adjacency)
        if controller.state.n != self.n:
            raise ValueError("gossip and optimization graphs disagree")
        if controller.state.rows != config.objective.gossip_rows:
            raise ValueError("gossip state rows do not match objective coupling")
        self._formal_weight_grid = _formal_weight_grid_contract(self.adjacency, config)
        self.formal_weight_quantum = (
            self._formal_weight_grid.quantum
            if self._formal_weight_grid is not None
            else None
        )
        self.formal_weight_grid_total_units = (
            self._formal_weight_grid.total_units
            if self._formal_weight_grid is not None
            else None
        )
        self.formal_weight_grid_initial_passed = (
            True if self._formal_weight_grid is not None else None
        )
        self.formal_weight_grid_source = (
            self._formal_weight_grid.source
            if self._formal_weight_grid is not None
            else None
        )
        self.formal_grid_floor = (
            self._formal_weight_grid.effective_floor
            if self._formal_weight_grid is not None
            else None
        )
        if self._formal_weight_grid is None:
            self.twice_weight_budget = float(self.adjacency.sum())
        else:
            exponent = _power_of_two_exponent(self._formal_weight_grid.quantum)
            assert exponent is not None
            self.twice_weight_budget = 2.0 * math.ldexp(
                float(self._formal_weight_grid.total_units), exponent
            )
        self.records: list[dict[str, object]] = []
        self._truth = (
            moments(self.adjacency, config.degree) if config.test_mode else None
        )

    @property
    def stats(self) -> CommunicationStats:
        return self.controller.stats

    def step_batch(
        self, centers: list[int] | tuple[int, ...], *, sweep: int, batch: int
    ) -> dict[str, object]:
        centers = [int(center) for center in centers]
        before_stats = self.stats.as_dict()
        certificates = self.controller.certify_batch(
            centers,
            mode=self.config.gossip_mode,
            target_rel_eps=self.config.target_rel_eps,
            max_events=(
                30_000
                if self.config.max_pairwise_events is None
                else self.config.max_pairwise_events
            ),
            fixed_events=self.config.fixed_pairwise_events,
            configured_eps_l2=self.config.configured_eps_l2,
        )
        k_parallel = max(len(centers), 1)
        truth_before = self._truth.copy() if self._truth is not None else None
        value_before = (
            float(truth_before @ self.config.C @ truth_before)
            if truth_before is not None
            else None
        )
        candidates: list[dict[str, object]] = []
        accepted: list[dict[str, object]] = []
        used_edges: set[tuple[int, int]] = set()
        for center, certificate in zip(centers, certificates):
            estimate = self.config.objective.assemble_estimate(
                self.n, self.twice_weight_budget, certificate.aggregate_estimate
            )
            candidate = worker_candidate(
                self.adjacency,
                center,
                estimate,
                certificate.eps_l2,
                self.config,
                k_parallel=k_parallel,
                truth_for_test=truth_before,
                formal_weight_quantum=self.formal_weight_quantum,
                formal_weight_grid_total_units=self.formal_weight_grid_total_units,
                formal_weight_grid_source=(
                    self._formal_weight_grid.source
                    if self._formal_weight_grid is not None
                    else None
                ),
            )
            candidate.update(
                envelope_eps_l2=certificate.eps_l2,
                envelope_relative_eps=certificate.relative_eps,
                gossip_capped=certificate.capped,
                pairwise_events_epoch=certificate.pairwise_events_used,
                envelope_rounds_epoch=certificate.protocol_rounds,
            )
            is_accepted = bool(candidate["accepted"])
            self.stats.record_attempt(is_accepted)
            candidates.append(candidate)
            if not is_accepted:
                continue
            candidate_edges = {tuple(sorted(edge)) for edge in candidate["edges"]}
            overlap = used_edges & candidate_edges
            if overlap:
                raise RuntimeError(f"parallel core-edge overlap: {sorted(overlap)[:3]}")
            used_edges.update(candidate_edges)
            accepted.append(candidate)

        updated = self.adjacency
        combined = np.zeros(self.config.degree + 1, dtype=float)
        for candidate in accepted:
            candidate_edge_weights = candidate.get("candidate_edge_weights")
            if self.config.certificate_policy == "post_armijo":
                if candidate_edge_weights is None:
                    raise RuntimeError(
                        "formal parallel candidate is missing certified edge weights"
                    )
                updated = apply_edge_weights(
                    updated,
                    candidate["edges"],
                    np.asarray(candidate_edge_weights),
                )
            else:
                updated = apply_delta(
                    updated, candidate["edges"], np.asarray(candidate["delta"])
                )
            combined += np.asarray(candidate["Delta"])

        joint_change = None
        harmful = False
        additivity_residual = None
        value_after = None
        if truth_before is not None:
            joint_change = float(
                combined @ self.config.objective.symmetric_coupling @ truth_before
                + combined @ self.config.C @ combined
            )
            exact_after = moments(updated, self.config.degree)
            additivity_residual = float(
                np.linalg.norm(exact_after - (truth_before + combined))
            )
            value_after = float(exact_after @ self.config.C @ exact_after)
            harmful = joint_change > self.config.harmful_tolerance
            self._truth = exact_after
        self.adjacency = updated
        for candidate in accepted:
            self.controller.state.inject_delta(
                int(candidate["center"]), np.asarray(candidate["Delta"])
            )
            self.stats.legacy_comm_rounds_proxy += 1

        after_stats = self.stats.as_dict()
        stat_delta = {
            key: int(after_stats[key]) - int(before_stats[key])
            for key in (
                "pairwise_events",
                "neighbor_messages",
                "scalar_transmissions",
                "envelope_rounds",
            )
        }
        record: dict[str, object] = {
            "sweep": int(sweep),
            "batch": int(batch),
            "centers": centers,
            "center_count": len(centers),
            "accepted_centers": [int(item["center"]) for item in accepted],
            "accepted": len(accepted),
            "attempted": len(candidates),
            "joint_true_change": joint_change,
            "joint_harmful": harmful,
            "moment_additivity_residual": additivity_residual,
            "J_before": value_before,
            "J_after": value_after,
            "candidate_reject_reasons": {
                reason: sum(item.get("reject_reason") == reason for item in candidates)
                for reason in sorted(
                    {str(item.get("reject_reason", "")) for item in candidates}
                )
                if reason
            },
            "candidate_backtracks": sum(
                int(item.get("backtracks", 0)) for item in candidates
            ),
            "maximum_envelope_eps_l2": max(
                (float(item.eps_l2) for item in certificates), default=0.0
            ),
            **{f"batch_{key}": value for key, value in stat_delta.items()},
            **after_stats,
        }
        self.records.append(record)
        return record

    def run(self, batches: list[list[int]], sweeps: int) -> list[dict[str, object]]:
        flattened = [center for batch in batches for center in batch]
        if sorted(flattened) != list(range(self.n)):
            raise ValueError("parallel batches must cover every center exactly once")
        for sweep in range(sweeps):
            for batch_offset, centers in enumerate(batches):
                self.step_batch(centers, sweep=sweep, batch=batch_offset)
        return self.records
