"""Bounded operator-policy prototype; not connected to an LLM or flight loop.

Only an allowlisted JSON policy is compiled. No generated code is executed.
Searches use a fixed current snapshot; complete candidates are compared using
the explicitly known arrival-time field. No dynamic optimality is claimed.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Integral
import time

import numpy as np

from .city_replan_trigger import ENTERING_COSTS, evaluate_route_change, risk_levels
from .city_search_methods import search, validate_path


SCHEMA = 'uav.operator_policy.v1'
FIELDS = frozenset({'schema', 'information_mode', 'trigger', 'cooldown_s',
                    'action_order', 'rejoin_steps', 'local_margin', 'weight',
                    'max_searches_per_event'})
ACTIONS = ('REUSE', 'LOCAL_RECONNECT', 'GLOBAL_ASTAR', 'GLOBAL_WASTAR')
GLOBAL_ACTIONS = frozenset({'GLOBAL_ASTAR', 'GLOBAL_WASTAR'})


@dataclass(frozen=True)
class OperatorPolicy:
    schema: str
    information_mode: str
    trigger: str
    cooldown_s: int
    action_order: tuple
    rejoin_steps: tuple
    local_margin: int
    weight: float
    max_searches_per_event: int
    normalized_json: str
    sha256: str


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON field: ' + key)
        result[key] = value
    return result


def _integer_choice(value, allowed, name):
    if type(value) is not int or value not in allowed:
        raise ValueError(name + ' must be one of ' + str(tuple(allowed)))
    return value


def compile_policy(proposal):
    """Compile a strict JSON string/object into immutable normalized values.

    ``information_mode='known'`` is mandatory: arrival-time scoring queries
    the supplied future field, rather than inferring it from a current map.
    Duplicate JSON keys, extra fields, code fences and arbitrary expressions
    are rejected. The function never evaluates or executes proposal content.
    """
    if isinstance(proposal, str):
        try:
            proposal = json.loads(proposal, object_pairs_hook=_object,
                                  parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError('proposal must be a plain JSON object') from exc
    if type(proposal) is not dict or set(proposal) != FIELDS:
        raise ValueError('policy fields must exactly match ' + ', '.join(sorted(FIELDS)))
    if proposal['schema'] != SCHEMA or proposal['information_mode'] != 'known':
        raise ValueError('schema v1 and information_mode known are required')
    if proposal['trigger'] not in ('route_change', 'route_change_or_arrival'):
        raise ValueError('unrecognized trigger')
    cooldown = _integer_choice(proposal['cooldown_s'], (10, 15, 20), 'cooldown_s')
    order = proposal['action_order']
    if (type(order) is not list or not 2 <= len(order) <= 4 or
            any(type(item) is not str or item not in ACTIONS for item in order) or
            len(set(order)) != len(order) or order[0] != 'REUSE' or order[-1] not in GLOBAL_ACTIONS):
        raise ValueError('action_order must start REUSE and end with a global action, without repeats')
    first_global = next(index for index, action in enumerate(order) if action in GLOBAL_ACTIONS)
    if any(action not in GLOBAL_ACTIONS for action in order[first_global:]):
        raise ValueError('global actions must be last')
    rejoins = proposal['rejoin_steps']
    if (type(rejoins) is not list or not 1 <= len(rejoins) <= 2 or
            any(type(value) is not int or value not in (10, 20) for value in rejoins) or
            len(set(rejoins)) != len(rejoins)):
        raise ValueError('rejoin_steps must be a nonempty distinct subset of [10,20]')
    margin = _integer_choice(proposal['local_margin'], (6, 10), 'local_margin')
    weight = proposal['weight']
    if type(weight) not in (int, float) or weight not in (1.2, 1.5):
        raise ValueError('weight must be 1.2 or 1.5')
    maximum = _integer_choice(proposal['max_searches_per_event'], (1, 2, 3), 'max_searches_per_event')
    normalized = dict(schema=SCHEMA, information_mode='known', trigger=proposal['trigger'],
                      cooldown_s=cooldown, action_order=list(order), rejoin_steps=sorted(rejoins),
                      local_margin=margin, weight=float(weight), max_searches_per_event=maximum)
    encoded = json.dumps(normalized, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return OperatorPolicy(SCHEMA, 'known', normalized['trigger'], cooldown, tuple(order),
                          tuple(sorted(rejoins)), margin, float(weight), maximum, encoded,
                          hashlib.sha256(encoded.encode()).hexdigest())


def _policy(policy):
    if not isinstance(policy, OperatorPolicy):
        raise ValueError('a compiled OperatorPolicy is required')
    # Recompile canonical JSON so a manually constructed dataclass cannot
    # smuggle mutable/out-of-schema settings past the compiler.
    if compile_policy(policy.normalized_json) != policy:
        raise ValueError('compiled policy normalization/checksum does not match')


def evaluate(policy, current_risk, adopted_risk, elapsed, arrival_risk=None):
    """Numerical trigger; current/adopted vectors exclude the current voxel.

    Existing route-change thresholds remain fixed; only cooldown is selected.
    Arrival mode additionally checks the first 15 future entering points, with
    risk >= .6 at >= 3 points. Both rules respect the selected cooldown;
    exhausted routes retain the existing immediate-replan exception.
    """
    _policy(policy)
    result = evaluate_route_change(current_risk, adopted_risk, elapsed)
    cooldown = result['elapsed_since_plan_s'] < policy.cooldown_s
    arrival_count = 0
    if arrival_risk is not None:
        risk_levels(arrival_risk)  # Reject malformed, NaN or out-of-range data.
        arrival = np.asarray(arrival_risk, dtype=float)
        if len(arrival) != result['remaining_points']:
            raise ValueError('arrival_risk must describe the same remaining entering points')
        arrival_count = int(np.count_nonzero(arrival[:15] >= .6))
    elif policy.trigger == 'route_change_or_arrival':
        raise ValueError('known arrival_risk is required for arrival trigger')
    arrival_trigger = policy.trigger == 'route_change_or_arrival' and arrival_count >= 3
    candidate = result['trigger_candidate'] or arrival_trigger
    bypass = result['exhausted'] or result['invalid']
    reason = result['trigger_candidate_reason']
    if not reason and arrival_trigger:
        reason = 'known_arrival_high_risk'
    result.update(policy_sha256=policy.sha256, information_mode='known',
                  trigger=policy.trigger, cooldown=cooldown, min_replan_interval_s=policy.cooldown_s,
                  arrival_window_points=15, arrival_min_risk=.6, arrival_min_count=3,
                  arrival_high_risk_points=arrival_count, arrival_trigger_candidate=arrival_trigger,
                  trigger_candidate=bool(candidate), trigger_candidate_reason=reason,
                  cooldown_bypassed=bool(bypass and cooldown),
                  should_replan=bool(candidate and (bypass or not cooldown)))
    if candidate:
        result['reason'] = 'cooldown' if cooldown and not bypass else reason
    return result


def _fees(risks):
    values = np.asarray(risks)
    levels = risk_levels(values.reshape(-1))
    return ENTERING_COSTS[levels].reshape(values.shape)


def _arrival_cost(world, path, starttime):
    if len(path) <= 1:
        return 0.0
    values = world.points(np.asarray(path[1:]), starttime + np.arange(1, len(path)))
    if np.shape(values) != (len(path) - 1,):
        raise ValueError('world.points must return one risk per entering point')
    return float(_fees(values).sum())


def _first_goal(path, goal):
    points = list(path)
    for index, point in enumerate(points):
        if tuple(point) == tuple(goal):
            return points[:index + 1]
    return points


def apply_policy(policy, occupancy, world, current, starttime, goal, remaining_path, deadline):
    """Propose/score a remaining route; does not execute a flight action.

    One local rejoin candidate consumes one search, including failures. Local
    search masks only a copied map outside the current/rejoin bounding box.
    Every candidate is checked on the true map and scored over its complete
    arrival-time suffix. Changes require an improvement of at least 1.0.
    Invalid original routes fail explicitly; no illegal-route fallback exists.
    """
    _policy(policy)
    began = time.monotonic()
    if isinstance(starttime, (bool, np.bool_)) or not isinstance(starttime, Integral) or not 0 <= starttime <= 400:
        raise ValueError('starttime must be an integer executed step in [0,400]')
    starttime = int(starttime)
    deadline = float(deadline)
    if math.isnan(deadline):
        raise ValueError('deadline must not be NaN')
    occupied = np.asarray(occupancy)
    records, attempts = [], []
    state = dict(policy_sha256=policy.sha256, information_mode='known', prototype_only=True,
                 closed_loop_llm=False, dynamic_optimality_claim=False, planning_cost_mode='current_snapshot',
                 success=False, status='FAIL', failure_reason=None, adopted=False, path=None,
                 path_cost=None, original_cost=None, improvement=0., candidates=records,
                 searches=attempts, search_count=0, expanded_nodes=0, search_runtime_s=0., wall_s=0.)

    def finish():
        state.update(search_count=len(attempts), expanded_nodes=sum(r['expanded_nodes'] for r in attempts),
                     search_runtime_s=sum(r['runtime'] for r in attempts), wall_s=time.monotonic() - began)
        return state

    try:
        # Full original route validation occurs before first-goal truncation.
        original, _ = validate_path(occupied, np.ones(occupied.shape), remaining_path, current, goal)
        original = _first_goal(original, goal)
        original, _ = validate_path(occupied, np.ones(occupied.shape), original, current, goal)
        if starttime + len(original) - 1 > 400:
            raise ValueError('original route exceeds remaining 400-step flight budget')
        baseline = _arrival_cost(world, original, starttime)
    except (ValueError, TypeError, IndexError) as exc:
        state['failure_reason'] = 'invalid_original_route:' + str(exc)
        return finish()
    state.update(success=True, status='KEEP', path=original, path_cost=baseline, original_cost=baseline)
    records.append(dict(action='REUSE', success=True, path=original, complete_arrival_cost=baseline,
                        failure_reason=None, searches_used=0))
    if time.monotonic() >= deadline:
        state['failure_reason'] = 'deadline_before_search; kept_valid_original'
        return finish()
    try:
        risk = np.asarray(world.field(starttime))
        if risk.shape != occupied.shape:
            raise ValueError('world.field shape differs from occupancy')
        costs = _fees(risk)
    except (ValueError, TypeError) as exc:
        state['failure_reason'] = 'invalid_snapshot:' + str(exc)
        return finish()

    best = None

    def attempt(action, endpoint, masked, rejoin=None, bounds=None):
        nonlocal best
        record = dict(action=action, rejoin_step=rejoin, success=False, failure_reason=None,
                      path=None, complete_arrival_cost=None, searches_used=0)
        records.append(record)
        if len(attempts) >= policy.max_searches_per_event:
            record['failure_reason'] = 'event_search_budget'
            return
        if time.monotonic() >= deadline:
            record['failure_reason'] = 'deadline_before_search'
            return
        started = time.monotonic()
        method = 'weighted_astar' if action == 'GLOBAL_WASTAR' else 'astar'
        evidence = dict(action=action, rejoin_step=rejoin, method=method, bbox=bounds,
                        weight=policy.weight if method == 'weighted_astar' else 1.,
                        success=False, failure_reason=None, runtime=0., expanded_nodes=0)
        attempts.append(evidence)
        record['searches_used'] = 1
        try:
            result = search(masked, costs, tuple(current), tuple(endpoint), method=method,
                            weight=policy.weight, deadline=deadline)
            evidence.update(success=bool(result['success']), failure_reason=result.get('failure_reason'),
                            runtime=float(result.get('runtime', time.monotonic() - started)),
                            expanded_nodes=int(result.get('expanded_nodes', 0)))
            if not result['success']:
                record['failure_reason'] = result.get('failure_reason') or 'search_failed'
                return
            leg, _ = validate_path(masked, costs, result['path'], current, endpoint)
            candidate = leg + (original[rejoin + 1:] if rejoin is not None else [])
            candidate = _first_goal(candidate, goal)
            candidate, _ = validate_path(occupied, costs, candidate, current, goal)
            if starttime + len(candidate) - 1 > 400:
                raise ValueError('candidate exceeds remaining 400-step flight budget')
            fee = _arrival_cost(world, candidate, starttime)
            record.update(success=True, path=candidate, complete_arrival_cost=fee,
                          improvement=baseline - fee)
            if time.monotonic() >= deadline:
                record.update(success=False, failure_reason='deadline_after_search_or_validation')
                return
            if baseline - fee >= 1. and (best is None or fee < best['complete_arrival_cost']):
                best = record
        except Exception as exc:
            evidence['failure_reason'] = 'candidate_exception:' + repr(exc)
            record['failure_reason'] = evidence['failure_reason']
            evidence['runtime'] = max(evidence['runtime'], time.monotonic() - started)

    for action in policy.action_order[1:]:
        if action == 'LOCAL_RECONNECT':
            for rejoin in policy.rejoin_steps:
                if rejoin >= len(original):
                    records.append(dict(action=action, rejoin_step=rejoin, success=False, path=None,
                                        complete_arrival_cost=None, searches_used=0,
                                        failure_reason='rejoin_outside_remaining_route'))
                    continue
                endpoint = original[rejoin]
                lower = np.maximum(np.minimum(current, endpoint) - policy.local_margin, 0)
                upper = np.minimum(np.maximum(current, endpoint) + policy.local_margin,
                                   np.asarray(occupied.shape) - 1)
                local = np.ones(occupied.shape, dtype=bool)
                slices = tuple(slice(int(a), int(b) + 1) for a, b in zip(lower, upper))
                local[slices] = occupied[slices]
                attempt(action, endpoint, local, rejoin, [lower.tolist(), upper.tolist()])
        else:
            attempt(action, goal, occupied, bounds=None)
    if best is not None:
        state.update(status='ADOPT', adopted=True, path=best['path'], path_cost=best['complete_arrival_cost'],
                     improvement=baseline - best['complete_arrival_cost'], chosen_action=best['action'])
    else:
        state['chosen_action'] = 'REUSE'
    return finish()
