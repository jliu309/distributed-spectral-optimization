"""Deterministic projections for budgeted edge weights."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StableProxResult:
    """Float64-realizable projection metadata for formal certification."""

    delta: np.ndarray
    candidate_weights: np.ndarray
    intended_delta: np.ndarray
    intended_budget_residual: float
    applied_budget_residual: float
    intended_applied_delta_residual: float
    application_delta_residual: float
    floor_residual: float
    correction_iterations: int
    materialization_residual: float
    materialization_tolerance: float
    materialization_passed: bool
    prox_kkt_residual: float
    prox_kkt_tolerance: float
    prox_kkt_passed: bool
    projection_vi_residual: float
    projection_vi_tolerance: float
    projection_vi_passed: bool
    exact_budget_passed: bool
    exact_application_passed: bool
    exact_floor_passed: bool
    normal_cone_residual_upper: float
    normal_cone_residual_estimate: float
    normal_cone_roundoff_upper: float
    projection_distance_upper: float
    exact_materialization_noop_fallback: bool
    exact_grid_used: bool
    exact_grid_quantum: float | None
    exact_grid_adjustments: int
    exact_grid_attempts: int


def project_bounded_simplex(
    values: np.ndarray, total: float, lower_bound: float
) -> np.ndarray:
    """Euclidean projection onto ``{x: sum(x)=total, x>=lower_bound}``."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("values must be a nonempty vector")
    residual = float(total) - values.size * float(lower_bound)
    tolerance = 64.0 * np.finfo(float).eps * max(abs(total), 1.0)
    if residual < -tolerance:
        raise ValueError("bounded simplex is infeasible")
    if residual <= tolerance:
        return np.full_like(values, lower_bound)

    shifted = values - lower_bound
    ordered = np.sort(shifted)[::-1]
    cumulative = np.cumsum(ordered)
    candidates = ordered - (cumulative - residual) / np.arange(1, values.size + 1)
    positive = np.flatnonzero(candidates > 0.0)
    if positive.size == 0:
        threshold = (cumulative[-1] - residual) / values.size
    else:
        rho = int(positive[-1])
        threshold = (cumulative[rho] - residual) / (rho + 1)
    projected = np.maximum(shifted - threshold, 0.0) + lower_bound

    # Correct only the rounding residue, without changing the active set.
    error = float(total) - float(projected.sum())
    free = np.flatnonzero(projected > lower_bound + tolerance)
    if free.size:
        projected[free] += error / free.size
    elif abs(error) > tolerance:
        projected[np.argmax(values)] += error
    return projected


def feasible_prox(
    weights: np.ndarray, proposed_delta: np.ndarray, weight_floor: float
) -> np.ndarray:
    """Project a proposed update onto budget conservation and weight floors."""
    weights = np.asarray(weights, dtype=float)
    proposed_delta = np.asarray(proposed_delta, dtype=float)
    if weights.shape != proposed_delta.shape or weights.ndim != 1:
        raise ValueError("weights and proposed_delta must be equal-length vectors")
    projected_weights = project_bounded_simplex(
        weights + proposed_delta, float(weights.sum()), weight_floor
    )
    return projected_weights - weights


def _budget_neutral_displacement_projection(
    proposed_delta: np.ndarray, lower_bounds: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Project directly in displacement coordinates without weight subtraction."""
    proposed = np.asarray(proposed_delta, dtype=float)
    lower = np.asarray(lower_bounds, dtype=float)
    proposed_ld = proposed.astype(np.longdouble)
    lower_ld = lower.astype(np.longdouble)
    breakpoints_ld = proposed_ld - lower_ld
    order = np.argsort(-breakpoints_ld, kind="stable")
    ordered_lower = lower_ld[order]
    suffix_lower = np.zeros(len(order) + 1, dtype=np.longdouble)
    for offset in range(len(order) - 1, -1, -1):
        suffix_lower[offset] = suffix_lower[offset + 1] + ordered_lower[offset]
    free_proposed = np.longdouble(0.0)
    threshold: np.longdouble | None = None
    free_count = 0
    for count, index in enumerate(order, start=1):
        free_proposed += proposed_ld[index]
        active_lower = suffix_lower[count]
        candidate = (free_proposed + active_lower) / np.longdouble(count)
        lower_breakpoint = breakpoints_ld[index]
        next_breakpoint = (
            breakpoints_ld[order[count]]
            if count < len(order)
            else -np.longdouble(np.inf)
        )
        if candidate <= lower_breakpoint and candidate >= next_breakpoint:
            threshold = candidate
            free_count = count
            break
    if threshold is None:
        raise FloatingPointError("bounded displacement projection found no active set")
    projected = np.maximum(proposed_ld - threshold, lower_ld).astype(float)
    free_mask = np.zeros(len(projected), dtype=bool)
    free_mask[order[:free_count]] = True

    # Remove the accurately accumulated rounding residue on a free coordinate.
    tolerance = (
        64.0
        * np.finfo(float).eps
        * max(float(np.linalg.norm(projected, ord=1)), np.finfo(float).tiny)
    )
    for _ in range(4):
        residual = math.fsum(float(value) for value in projected)
        if abs(residual) <= tolerance:
            break
        free = np.flatnonzero(free_mask & (projected > lower))
        if free.size == 0:
            raise FloatingPointError("budget correction has no free displacement")
        index = int(free[np.argmax(projected[free] - lower[free])])
        corrected = float(projected[index]) - residual
        if corrected < lower[index] - tolerance:
            raise FloatingPointError("budget correction violates the weight floor")
        projected[index] = max(corrected, lower[index])
    return projected, free_mask


def _two_sum_error(left: float, right: float) -> tuple[float, float]:
    """Return ``sum, error`` with ``sum + error == left + right`` exactly."""
    total = float(left) + float(right)
    virtual_right = total - float(left)
    error = (float(left) - (total - virtual_right)) + (float(right) - virtual_right)
    return total, error


def _exact_applied_delta(
    candidate: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, bool, float]:
    """Audit that every stored displacement is the exact float difference.

    With exact coordinate subtraction, a correctly rounded ``math.fsum`` of
    zero also certifies an exact dyadic zero: the smallest nonzero exact sum of
    binary64 inputs is one subnormal quantum, which cannot round to zero.
    """
    applied = np.empty_like(candidate)
    exact = True
    subtraction_error = 0.0
    for index, (new, old) in enumerate(zip(candidate, weights, strict=True)):
        value, error = _two_sum_error(float(new), -float(old))
        applied[index] = value
        exact = exact and error == 0.0
        subtraction_error = math.fsum((subtraction_error, abs(error)))
    return applied, exact, subtraction_error


def _power_of_two_exponent(value: float) -> int | None:
    """Return ``e`` exactly when ``value == 2**e`` is finite and positive."""
    if not math.isfinite(value) or value <= 0.0:
        return None
    significand, exponent = math.frexp(float(value))
    return exponent - 1 if significand == 0.5 else None


def _exact_grid_units(values: np.ndarray, quantum: float) -> np.ndarray | None:
    """Return exact integer units for binary64 values on a power-of-two grid."""
    exponent = _power_of_two_exponent(float(quantum))
    if exponent is None:
        return None
    units: list[int] = []
    for value in np.asarray(values, dtype=float):
        try:
            scaled = math.ldexp(float(value), -exponent)
        except OverflowError:
            return None
        if not math.isfinite(scaled) or abs(scaled) >= 2**53 or not scaled.is_integer():
            return None
        integer = int(scaled)
        if math.ldexp(float(integer), exponent) != float(value):
            return None
        units.append(integer)
    return np.asarray(units, dtype=np.int64)


def _ceil_grid_units(value: float, quantum: float) -> int:
    """Compute ``ceil(value / quantum)`` in exact integer arithmetic."""
    if _power_of_two_exponent(float(quantum)) is None:
        raise ValueError("grid quantum must be a positive finite power of two")
    value_numerator, value_denominator = float(value).as_integer_ratio()
    quantum_numerator, quantum_denominator = float(quantum).as_integer_ratio()
    numerator = value_numerator * quantum_denominator
    denominator = value_denominator * quantum_numerator
    return -((-numerator) // denominator)


def _common_grid_budget_materialization(
    intended: np.ndarray,
    candidate: np.ndarray,
    weights: np.ndarray,
    weight_floor: float,
    *,
    fixed_quantum: float | None = None,
) -> tuple[np.ndarray, np.ndarray, int, float, int] | None:
    """Quantize a prox displacement on a shared binary grid with zero sum.

    A common power-of-two quantum makes every integer displacement comparable
    before it is added to heterogeneous incumbent weights.  With an explicit
    fixed quantum, incumbent weights themselves must already lie on the grid;
    candidate weights are then materialized from absolute integer units.  This
    is the formal invariant used across solver activations.  Without an
    explicit quantum, the adaptive loop is retained only for direct diagnostic
    calls and may fail at a binade-congruence hole.
    """
    intended = np.asarray(intended, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if fixed_quantum is None:
        local_ulps = np.concatenate(
            (np.abs(np.spacing(weights)), np.abs(np.spacing(candidate)))
        )
        quantum = float(np.max(local_ulps, initial=np.finfo(float).smallest_subnormal))
        attempts = range(1, 17)
    else:
        quantum = float(fixed_quantum)
        attempts = range(1, 2)
    if not math.isfinite(quantum) or quantum <= 0.0:
        return None
    if _power_of_two_exponent(quantum) is None:
        return None

    for attempt in attempts:
        current_units = _exact_grid_units(weights, quantum)
        if fixed_quantum is not None and current_units is None:
            return None
        if np.longdouble(float(np.max(np.abs(intended), initial=0.0))) >= (
            np.longdouble(quantum) * np.longdouble(2**62)
        ):
            if fixed_quantum is not None:
                return None
            quantum *= 2.0
            continue
        scaled = intended.astype(np.longdouble) / np.longdouble(quantum)
        if np.any(np.abs(scaled) >= np.longdouble(2**62)):
            if fixed_quantum is not None:
                return None
            quantum *= 2.0
            continue
        integer_step = np.rint(scaled).astype(np.int64)
        if current_units is None:
            lower_scaled = (
                np.longdouble(float(weight_floor)) - weights.astype(np.longdouble)
            ) / np.longdouble(quantum)
            lower_integer = np.ceil(lower_scaled).astype(np.int64)
        else:
            floor_units = _ceil_grid_units(float(weight_floor), quantum)
            if abs(floor_units) >= 2**53:
                return None
            lower_integer = floor_units - current_units
        integer_step = np.maximum(integer_step, lower_integer)
        adjustments = 0
        balance = -sum(int(value) for value in integer_step)
        while balance != 0:
            residual = scaled - integer_step.astype(np.longdouble)
            if balance > 0:
                index = int(np.argmax(residual))
                integer_step[index] += 1
                balance -= 1
            else:
                eligible = np.flatnonzero(integer_step > lower_integer)
                if eligible.size == 0:
                    break
                index = int(eligible[np.argmin(residual[eligible])])
                integer_step[index] -= 1
                balance += 1
            adjustments += 1
            if adjustments > 4 * len(integer_step):
                break
        if balance != 0:
            if fixed_quantum is not None:
                return None
            quantum *= 2.0
            continue

        grid_delta = (
            integer_step.astype(np.longdouble) * np.longdouble(quantum)
        ).astype(float)
        if current_units is None:
            grid_candidate = weights + grid_delta
        else:
            candidate_units = current_units + integer_step
            if np.any(np.abs(candidate_units.astype(np.longdouble)) >= 2**53) or sum(
                int(value) for value in candidate_units
            ) != sum(int(value) for value in current_units):
                return None
            grid_candidate = (
                candidate_units.astype(np.longdouble) * np.longdouble(quantum)
            ).astype(float)
            if not np.array_equal(
                _exact_grid_units(grid_candidate, quantum), candidate_units
            ):
                return None
        if np.any(grid_candidate < float(weight_floor)):
            if fixed_quantum is not None:
                return None
            quantum *= 2.0
            continue
        applied, application_exact, _ = _exact_applied_delta(grid_candidate, weights)
        budget_exact = math.fsum(float(value) for value in applied) == 0.0
        if application_exact and budget_exact and np.array_equal(applied, grid_delta):
            return grid_candidate, applied, adjustments, quantum, attempt
        if fixed_quantum is not None:
            return None
        quantum *= 2.0
    return None


def _try_exact_budget_materialization(
    candidate: np.ndarray,
    intended: np.ndarray,
    weights: np.ndarray,
    weight_floor: float,
    *,
    fixed_quantum: float | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    int,
    bool,
    bool,
    bool,
    bool,
    float | None,
    int,
    int,
]:
    """Materialize only a common-grid, exactly neutral formal displacement."""

    candidate = np.asarray(candidate, dtype=float).copy()
    weights = np.asarray(weights, dtype=float)
    grid = _common_grid_budget_materialization(
        intended,
        candidate,
        weights,
        float(weight_floor),
        fixed_quantum=fixed_quantum,
    )
    if grid is not None:
        grid_candidate, grid_delta, adjustments, quantum, attempts = grid
        return (
            grid_candidate,
            grid_delta,
            adjustments,
            True,
            True,
            False,
            True,
            quantum,
            adjustments,
            attempts,
        )

    # Grid failure is unresolved in the formal path.  The incumbent is returned
    # only as a non-mutating diagnostic carrier; the solver hard-rejects the
    # fallback and publication audits require its count to be zero.
    incumbent = weights.copy()
    incumbent_delta, incumbent_application, _ = _exact_applied_delta(incumbent, weights)
    incumbent_budget = math.fsum(float(value) for value in incumbent_delta) == 0.0
    incumbent_floor = bool(np.all(incumbent >= float(weight_floor)))
    if incumbent_application and incumbent_budget and incumbent_floor:
        return (
            incumbent,
            incumbent_delta,
            0,
            True,
            True,
            True,
            False,
            None,
            0,
            0,
        )
    return candidate, candidate - weights, 0, False, False, False, False, None, 0, 0


def _normal_cone_residual_upper(
    proposed: np.ndarray,
    applied: np.ndarray,
    candidate: np.ndarray,
    weight_floor: float,
) -> tuple[float, float, float]:
    """Bound ``dist(proposed-applied, N_K(applied))`` from above.

    Here ``K={d: 1^T d=0, weights+d>=weight_floor}`` and the candidate is
    already audited as exactly feasible.  A concrete normal is constructed:
    it has a common multiplier on actual free coordinates and a nonpositive
    lower-bound multiplier on coordinates stored exactly at the floor.
    The computed binary64 common multiplier is itself the chosen exact real
    normal parameter; it need not equal the residual-minimizing multiplier.
    Consequently, approximation error in selecting that multiplier can only
    loosen the bound and is not an unaccounted arithmetic error.
    Each two-operation coordinate residual is enlarged by two local ULPs;
    normwise triangle inequalities then give a directed upper bound.  The
    strong monotonicity of ``I + N_K`` also makes this an upper bound on the
    distance to the exact Euclidean projection.
    """
    free = np.asarray(candidate > float(weight_floor), dtype=bool)
    multipliers = proposed - applied
    if np.any(free):
        multiplier = math.fsum(float(value) for value in multipliers[free]) / int(
            np.count_nonzero(free)
        )
    else:
        multiplier = float(np.max(multipliers, initial=0.0))

    residual = np.zeros_like(applied)
    roundoff = np.zeros_like(applied)
    for index in range(len(applied)):
        first = float(proposed[index]) - float(applied[index])
        coordinate = first - multiplier
        ulp_first = abs(float(np.spacing(first)))
        ulp_coordinate = abs(float(np.spacing(coordinate)))
        roundoff[index] = math.fsum((ulp_first, ulp_coordinate))
        if free[index]:
            residual[index] = coordinate
        else:
            residual[index] = max(coordinate, 0.0)
    estimate = math.hypot(*(float(value) for value in residual))
    roundoff_upper = math.hypot(*(float(value) for value in roundoff))
    upper = math.fsum(
        (
            float(np.nextafter(estimate, np.inf)),
            float(np.nextafter(roundoff_upper, np.inf)),
        )
    )
    upper = float(np.nextafter(upper, np.inf))
    return upper, estimate, roundoff_upper


def _prox_optimality_metrics(
    proposed: np.ndarray,
    intended: np.ndarray,
    applied: np.ndarray,
    candidate: np.ndarray,
    weight_floor: float,
    intended_free: np.ndarray,
) -> tuple[float, float, bool, float, float, bool, float, float, bool]:
    """Return scaled KKT and projection-VI checks for a materialized prox.

    The high-precision projection's active set defines free versus active
    coordinates; this avoids reclassifying a pinned coordinate merely because
    materializing ``weight + lower_bound`` lands one ULP above the floor. The
    KKT residual is the largest multiplier mismatch or dual violation after
    subtracting eight local candidate ULPs. Its remaining tolerance is
    relative to the displacement problem, not to the (possibly much larger)
    edge weights. The projection-VI tolerance propagates both allowances
    through the applied displacement.
    """
    free = np.asarray(intended_free, dtype=bool)
    active = ~free
    multipliers = proposed - applied
    materialization_residual = float(np.linalg.norm(applied - intended))
    materialization_scale = max(
        float(np.linalg.norm(intended)),
        float(np.linalg.norm(applied)),
        np.finfo(float).tiny,
    )
    # Two 128*sqrt(m)*sqrt(eps) block-rounding stages cover materializing the
    # candidate weights and subtracting them back to the applied displacement;
    # the same allowance also covers one free-coordinate budget correction.
    materialization_tolerance = (
        256.0
        * math.sqrt(len(applied))
        * float(np.sqrt(np.finfo(float).eps))
        * materialization_scale
    )
    materialization_passed = bool(materialization_residual <= materialization_tolerance)
    coordinate_allowance = np.abs(applied - intended) + 8.0 * np.abs(
        np.spacing(candidate)
    )
    if np.any(free):
        free_values = multipliers[free]
        threshold = math.fsum(float(value) for value in free_values) / len(free_values)
        coordinate_residual = np.zeros_like(multipliers)
        coordinate_residual[free] = np.abs(free_values - threshold)
        coordinate_residual[active] = np.maximum(multipliers[active] - threshold, 0.0)
        multiplier_residual = float(
            np.max(
                np.maximum(coordinate_residual - coordinate_allowance, 0.0),
                initial=0.0,
            )
        )
        active_bound_residual = float(
            np.max(
                np.maximum(
                    candidate[active]
                    - float(weight_floor)
                    - coordinate_allowance[active],
                    0.0,
                ),
                initial=0.0,
            )
        )
        kkt_residual = max(multiplier_residual, active_bound_residual)
    else:
        # When the feasible set is a singleton, a threshold at the largest
        # active multiplier satisfies every dual inequality.
        threshold = float(np.max(multipliers, initial=0.0))
        kkt_residual = float(
            np.max(
                np.maximum(
                    candidate - float(weight_floor) - coordinate_allowance,
                    0.0,
                ),
                initial=0.0,
            )
        )
    kkt_scale = max(
        float(np.max(np.abs(proposed), initial=0.0)),
        float(np.max(np.abs(applied), initial=0.0)),
        abs(threshold),
        np.finfo(float).tiny,
    )
    # The common-multiplier projection is accepted under a normwise backward
    # error model: sqrt(eps) is the displacement-relative precision and
    # sqrt(m) converts coordinate roundoff to a block norm. The factor eight
    # covers the sort/active-set and multiplier reductions. Large incumbent
    # edge weights never enter this scale, so they cannot mask a candidate
    # whose materialization is large relative to the proposed displacement.
    kkt_tolerance = (
        8.0 * math.sqrt(len(applied)) * float(np.sqrt(np.finfo(float).eps)) * kkt_scale
    )

    delta_squared = float(applied @ applied)
    proposed_inner_delta = float(proposed @ applied)
    vi_residual = max(delta_squared - proposed_inner_delta, 0.0)
    quadratic_scale = max(
        delta_squared,
        abs(proposed_inner_delta),
        float(np.linalg.norm(proposed) * np.linalg.norm(applied)),
        np.finfo(float).tiny,
    )
    vi_tolerance = (
        512.0 * np.finfo(float).eps * quadratic_scale
        + kkt_tolerance * float(np.linalg.norm(applied, ord=1))
        + float(coordinate_allowance @ np.abs(applied))
    )
    return (
        kkt_residual,
        kkt_tolerance,
        bool(kkt_residual <= kkt_tolerance),
        vi_residual,
        vi_tolerance,
        bool(vi_residual <= vi_tolerance),
        materialization_residual,
        materialization_tolerance,
        materialization_passed,
    )


def stable_feasible_prox(
    weights: np.ndarray,
    proposed_delta: np.ndarray,
    weight_floor: float,
    *,
    exact_contract: bool = False,
    formal_weight_quantum: float | None = None,
) -> StableProxResult:
    """Return a budget-neutral prox step that is realizable in float64.

    Unlike :func:`feasible_prox`, this formal-path implementation projects in
    displacement coordinates. It then makes the candidate edge weights the
    source of truth and reduces the accurately summed applied-displacement
    residue. ``application_delta_residual`` is only a reconstruction
    diagnostic: the certified candidate must be applied by assigning
    ``candidate_weights`` directly, rather than by recomputing ``weights +
    delta``.
    """
    weights = np.asarray(weights, dtype=float)
    proposed = np.asarray(proposed_delta, dtype=float)
    if weights.shape != proposed.shape or weights.ndim != 1 or weights.size == 0:
        raise ValueError("weights and proposed_delta must be equal-length vectors")
    if not np.all(np.isfinite(weights)) or not np.all(np.isfinite(proposed)):
        raise ValueError("weights and proposed_delta must be finite")
    if not np.isfinite(weight_floor):
        raise ValueError("weight_floor must be finite")
    if formal_weight_quantum is not None:
        if not exact_contract:
            raise ValueError("formal_weight_quantum requires exact_contract")
        if _power_of_two_exponent(float(formal_weight_quantum)) is None:
            raise ValueError(
                "formal_weight_quantum must be a positive finite power of two"
            )
    lower = float(weight_floor) - weights
    intended, intended_free = _budget_neutral_displacement_projection(proposed, lower)
    intended_budget_residual = abs(math.fsum(float(value) for value in intended))
    candidate = weights + intended
    candidate = np.maximum(candidate, float(weight_floor))
    # The long-double active set is authoritative. Snapping its coordinates to
    # the exactly representable floor avoids turning cancellation in
    # ``weight + (floor - weight)`` into a spurious free coordinate.
    candidate[~intended_free] = float(weight_floor)

    if exact_contract:
        (
            candidate,
            applied,
            correction_iterations,
            exact_budget_passed,
            exact_application_passed,
            exact_materialization_noop_fallback,
            exact_grid_used,
            exact_grid_quantum,
            exact_grid_adjustments,
            exact_grid_attempts,
        ) = _try_exact_budget_materialization(
            candidate,
            intended,
            weights,
            float(weight_floor),
            fixed_quantum=formal_weight_quantum,
        )
    else:
        correction_free = intended_free & (candidate > float(weight_floor))
        visited: set[tuple[int, float]] = set()
        correction_iterations = 0
        for _ in range(16):
            applied = candidate - weights
            residual = math.fsum(float(value) for value in applied)
            budget_scale = max(
                math.fsum(abs(float(value)) for value in applied),
                np.finfo(float).tiny,
            )
            budget_tolerance = 64.0 * np.finfo(float).eps * budget_scale
            if abs(residual) <= budget_tolerance:
                break
            direction = -np.inf if residual > 0.0 else np.inf
            moves: list[tuple[float, float, int, float]] = []
            for index in np.flatnonzero(correction_free):
                old_applied = float(applied[index])
                alternatives = {
                    float(candidate[index]) - residual,
                    float(np.nextafter(candidate[index], direction)),
                }
                for corrected in alternatives:
                    if corrected < weight_floor or corrected == candidate[index]:
                        continue
                    key = (int(index), corrected)
                    if key in visited:
                        continue
                    new_applied = corrected - float(weights[index])
                    trial_residual = math.fsum((residual, new_applied - old_applied))
                    moves.append(
                        (
                            abs(trial_residual),
                            abs(corrected - float(candidate[index])),
                            int(index),
                            corrected,
                        )
                    )
            if not moves:
                break
            move = min(moves)
            if move[0] >= abs(residual):
                break
            _, _, index, corrected = move
            visited.add((index, corrected))
            candidate[index] = corrected
            correction_iterations += 1
        applied, exact_application_passed, _ = _exact_applied_delta(candidate, weights)
        exact_budget_passed = bool(
            exact_application_passed
            and math.fsum(float(value) for value in applied) == 0.0
        )
        exact_materialization_noop_fallback = False
        exact_grid_used = False
        exact_grid_quantum = None
        exact_grid_adjustments = 0
        exact_grid_attempts = 0
    reapplied = weights + applied
    (
        prox_kkt_residual,
        prox_kkt_tolerance,
        prox_kkt_passed,
        projection_vi_residual,
        projection_vi_tolerance,
        projection_vi_passed,
        materialization_residual,
        materialization_tolerance,
        materialization_passed,
    ) = _prox_optimality_metrics(
        proposed, intended, applied, candidate, weight_floor, intended_free
    )
    exact_floor_passed = bool(np.all(candidate >= float(weight_floor)))
    if exact_budget_passed and exact_application_passed and exact_floor_passed:
        (
            normal_cone_residual_upper,
            normal_cone_residual_estimate,
            normal_cone_roundoff_upper,
        ) = _normal_cone_residual_upper(
            proposed, applied, candidate, float(weight_floor)
        )
    else:
        normal_cone_residual_upper = math.inf
        normal_cone_residual_estimate = math.inf
        normal_cone_roundoff_upper = math.inf
    return StableProxResult(
        delta=applied,
        candidate_weights=candidate,
        intended_delta=intended,
        intended_budget_residual=intended_budget_residual,
        applied_budget_residual=abs(math.fsum(float(value) for value in applied)),
        intended_applied_delta_residual=float(np.linalg.norm(applied - intended)),
        application_delta_residual=float(np.linalg.norm(reapplied - candidate)),
        floor_residual=max(float(weight_floor) - float(np.min(candidate)), 0.0),
        correction_iterations=correction_iterations,
        materialization_residual=materialization_residual,
        materialization_tolerance=materialization_tolerance,
        materialization_passed=materialization_passed,
        prox_kkt_residual=prox_kkt_residual,
        prox_kkt_tolerance=prox_kkt_tolerance,
        prox_kkt_passed=prox_kkt_passed,
        projection_vi_residual=projection_vi_residual,
        projection_vi_tolerance=projection_vi_tolerance,
        projection_vi_passed=projection_vi_passed,
        exact_budget_passed=exact_budget_passed,
        exact_application_passed=exact_application_passed,
        exact_floor_passed=exact_floor_passed,
        normal_cone_residual_upper=normal_cone_residual_upper,
        normal_cone_residual_estimate=normal_cone_residual_estimate,
        normal_cone_roundoff_upper=normal_cone_roundoff_upper,
        projection_distance_upper=normal_cone_residual_upper,
        exact_materialization_noop_fallback=exact_materialization_noop_fallback,
        exact_grid_used=exact_grid_used,
        exact_grid_quantum=exact_grid_quantum,
        exact_grid_adjustments=exact_grid_adjustments,
        exact_grid_attempts=exact_grid_attempts,
    )
