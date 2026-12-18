"""Pure remaining-route event checks for the frozen urban snapshot experiment.

The runner checks every five executed actions and supplies *the same remaining
entering points* from two maps: the current snapshot and the frozen snapshot
when the route was adopted.  The current position is excluded.  Consumed route
points must be sliced from both vectors together; this module stores no state
and does not update the adopted reference after a non-triggering check.

This first trigger compares snapshots, not predicted arrival-time risk.  A
change elsewhere in the map is deliberately outside its inputs.  It therefore
does not claim to detect a newly improved alternative route away from the
adopted path.
"""
from __future__ import annotations

import math

import numpy as np


CHECK_INTERVAL_STEPS = 5
MIN_REPLAN_INTERVAL_S = 15.0
PERIODIC_REPLAN_INTERVAL_S = 10.0
COST_ABSOLUTE_THRESHOLD = 4.0
COST_RELATIVE_THRESHOLD = .05
BIN_ABSOLUTE_THRESHOLD = 3
BIN_RELATIVE_THRESHOLD = .08

# Preserve the author's float32 exponent table and scalar exp evaluation.
EXPONENT_LEVELS = np.array([-.5, 0., .5, 1., 1.5], dtype=np.float32)
ENTERING_COSTS = 1.0 + np.exp(EXPONENT_LEVELS).astype(np.float64)


def _risk_vector(values, label):
    if np.iscomplexobj(values):
        raise ValueError(f'{label} must contain real normalized risks')
    try:
        vector = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{label} must be a one-dimensional risk vector') from exc
    if vector.ndim != 1:
        raise ValueError(f'{label} must be a one-dimensional risk vector')
    if not np.all(np.isfinite(vector)) or np.any((vector < 0) | (vector > 1)):
        raise ValueError(f'{label} must contain finite risks in [0, 1]')
    return vector


def risk_levels(values):
    """Return the author's five bin IDs for normalized risks in ``[0, 1]``.

    Boundaries are 0.2, 0.4, 0.6 and 0.8; an exact boundary belongs to the
    higher bin, while 1.0 remains in bin four. Invalid risk data are rejected
    instead of converted to a safe or prior-valued entry.
    """
    risks = _risk_vector(values, 'values')
    return np.minimum((risks * 5).astype(np.int64), 4)


def evaluate_route_change(current_risk, adopted_risk, elapsed_since_plan_s, *,
                          invalid=False, exhausted=False, at_goal=False):
    """Return a JSON-ready event decision and all quantities used by it.

    ``current_risk`` and ``adopted_risk`` must be equal-length one-dimensional
    arrays for the remaining entering voxels, excluding the current position.
    The adopted vector comes from the last *adopted* plan's frozen snapshot,
    not the previous check. Both vectors may be empty for an exhausted route.

    The runner owns check timing and geometry validation. It must evaluate
    ``invalid``/``exhausted`` immediately rather than wait for the next regular
    check. These two conditions bypass the 15 s cooldown unless already at the
    goal. Risk decreases are recorded and never trigger a search themselves.
    """
    current = _risk_vector(current_risk, 'current_risk')
    adopted = _risk_vector(adopted_risk, 'adopted_risk')
    if current.shape != adopted.shape:
        raise ValueError('current_risk and adopted_risk must describe the same remaining points')
    try:
        elapsed = float(elapsed_since_plan_s)
    except (TypeError, ValueError) as exc:
        raise ValueError('elapsed_since_plan_s must be finite and nonnegative') from exc
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError('elapsed_since_plan_s must be finite and nonnegative')

    n = len(current)
    current_levels = np.minimum((current * 5).astype(np.int64), 4)
    adopted_levels = np.minimum((adopted * 5).astype(np.int64), 4)
    baseline_cost = float(ENTERING_COSTS[adopted_levels].sum())
    current_cost = float(ENTERING_COSTS[current_levels].sum())
    cost_change = current_cost - baseline_cost
    cost_threshold = max(COST_ABSOLUTE_THRESHOLD, baseline_cost * COST_RELATIVE_THRESHOLD)
    bin_threshold = max(BIN_ABSOLUTE_THRESHOLD, math.ceil(BIN_RELATIVE_THRESHOLD * n))
    worsened_bins = int(np.count_nonzero(current_levels > adopted_levels))
    improved_bins = int(np.count_nonzero(current_levels < adopted_levels))
    raw_change = current - adopted
    increased_points = int(np.count_nonzero(raw_change > 0))
    decreased_points = int(np.count_nonzero(raw_change < 0))
    cost_exceeded = cost_change >= cost_threshold
    bins_exceeded = worsened_bins >= bin_threshold
    cooldown = elapsed < MIN_REPLAN_INTERVAL_S
    exhausted = bool(exhausted or n == 0)
    result = dict(should_replan=False, reason='unchanged',
                  cooldown=bool(cooldown), cooldown_bypassed=False,
                  elapsed_since_plan_s=elapsed, min_replan_interval_s=MIN_REPLAN_INTERVAL_S,
                  remaining_points=n, baseline_remaining_cost=baseline_cost,
                  current_remaining_cost=current_cost, cost_change=cost_change,
                  cost_increase=max(0., cost_change), cost_threshold=cost_threshold,
                  cost_threshold_exceeded=bool(cost_exceeded),
                  worsened_bin_points=worsened_bins, improved_bin_points=improved_bins,
                  bin_threshold=bin_threshold, bin_threshold_exceeded=bool(bins_exceeded),
                  increased_risk_points=increased_points, decreased_risk_points=decreased_points,
                  max_risk_increase=float(max(0., raw_change.max())) if n else 0.,
                  max_risk_decrease=float(max(0., -raw_change.min())) if n else 0.,
                  invalid=bool(invalid), exhausted=exhausted, at_goal=bool(at_goal),
                  trigger_candidate=False, trigger_candidate_reason=None)

    if at_goal:
        result['reason'] = 'goal_reached'
        return result
    if invalid or exhausted:
        reason = 'invalid_remaining_route' if invalid else 'route_exhausted'
        result.update(should_replan=True, reason=reason,
                      trigger_candidate=True, trigger_candidate_reason=reason,
                      cooldown_bypassed=bool(cooldown))
        return result

    if cost_exceeded and bins_exceeded:
        reason = 'remaining_cost_and_risk_bins_deteriorated'
    elif cost_exceeded:
        reason = 'remaining_cost_deteriorated'
    elif bins_exceeded:
        reason = 'remaining_risk_bins_deteriorated'
    else:
        if decreased_points and not increased_points:
            result['reason'] = 'risk_decreased_only'
        elif decreased_points or increased_points:
            result['reason'] = 'change_below_threshold'
        return result

    result.update(trigger_candidate=True, trigger_candidate_reason=reason,
                  should_replan=not cooldown, reason='cooldown' if cooldown else reason)
    return result
