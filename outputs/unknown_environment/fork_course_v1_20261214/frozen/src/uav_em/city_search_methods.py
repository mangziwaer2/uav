"""Training-free search candidates on the same six-neighbor urban voxel graph.

All methods receive the *same* positive entering-voxel ``step_costs``.  Standard
A* uses the admissible lower bound ``min_free_cost * Manhattan``; the unchanged
paper-author A* remains a separate comparator in the experiment runner.  Here
Weighted A* inflates that stronger lower bound, which differs from S1's
``g + 1.5 * Manhattan`` implementation.

``reference_guided`` adds distance to supplied reference voxels to the queue
priority.  It is an adaptation inspired by reference/waypoint-guided search,
not a verbatim reproduction of LLM-A*.  Reference points never remove legal
actions, change edge costs, or approve a route.  Its first-goal result has no
general optimality bound.  Every search permits reopening an improved node.
"""
from __future__ import annotations

import heapq
import math
from numbers import Integral
import time

import numpy as np
from scipy.ndimage import distance_transform_edt


METHODS = ("astar", "weighted_astar", "reference_guided")


def _graph_arrays(occupancy, step_costs):
    occupied = np.asarray(occupancy)
    if occupied.ndim != 3 or any(size == 0 for size in occupied.shape):
        raise ValueError("occupancy must be a nonempty three-dimensional array")
    if not np.all((occupied == 0) | (occupied == 1)):
        raise ValueError("occupancy must contain only zero and one")
    occupied = occupied.astype(bool, copy=False)
    if np.iscomplexobj(step_costs):
        raise ValueError("step costs must be real")
    costs = np.asarray(step_costs, dtype=np.float64)
    if costs.shape != occupied.shape:
        raise ValueError("step_costs and occupancy must have the same shape")
    free_costs = costs[~occupied]
    if not np.all(np.isfinite(free_costs)) or np.any(free_costs <= 0):
        raise ValueError("free-voxel step costs must be finite and strictly positive")
    return occupied, costs


def _coordinate(point, shape, label):
    try:
        values = tuple(point)
    except TypeError as exc:
        raise ValueError(f"{label} must contain three integer coordinates") from exc
    if len(values) != 3 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral)
                               for v in values):
        raise ValueError(f"{label} must contain three integer coordinates")
    point = tuple(int(v) for v in values)
    if any(v < 0 or v >= size for v, size in zip(point, shape)):
        raise ValueError(f"{label} is outside the voxel grid")
    return point


def _validated_path(occupied, costs, path, start, goal):
    if path is None:
        raise ValueError("path must not be None")
    points = [_coordinate(point, occupied.shape, "path point") for point in path]
    if not points:
        raise ValueError("path must not be empty")
    if points[0] != start or points[-1] != goal:
        raise ValueError("path endpoints do not match start and goal")
    total = 0.0
    for index, point in enumerate(points):
        if occupied[point]:
            raise ValueError("path intersects an occupied voxel")
        if index:
            if sum(abs(a - b) for a, b in zip(points[index - 1], point)) != 1:
                raise ValueError("path must use only six-neighbor moves")
            total += float(costs[point])
    return points, total


def validate_path(occupancy, step_costs, path, start, goal):
    """Return ``(integer_points, entering_cost)`` or raise ``ValueError``.

    Start occupancy, every move, the complete endpoints, and the cost are
    checked independently.  The initial voxel itself incurs no entering cost.
    """
    occupied, costs = _graph_arrays(occupancy, step_costs)
    start = _coordinate(start, occupied.shape, "start")
    goal = _coordinate(goal, occupied.shape, "goal")
    return _validated_path(occupied, costs, path, start, goal)


def search(occupancy, step_costs, start, goal, *, method="astar", weight=1.5,
           reference_path=None, guidance_weight=1.0, incumbent_path=None,
           max_expansions=None, deadline=None):
    """Search a fixed graph without changing its legal actions or real costs.

    ``reference_path`` is a sequence of free voxel guidance points.  It may be
    sparse; proximity is measured to those supplied points, not to unverified
    connecting line segments.  A complete numerical path is usually preferable.
    ``incumbent_path`` must instead be a complete legal route.  Its recomputed
    cost is an upper bound for admissible pruning, never an unchecked shortcut.

    ``deadline`` is an absolute ``time.monotonic()`` value.  Exhausting either
    budget returns an explicit failure, including when an incumbent was given;
    no fallback route is silently substituted.  A verified incumbent can be
    returned successfully when the search proves it optimal.

    Queue ties favor larger true g, then flattened voxel ID, identically for
    all methods.  ``expanded_nodes`` counts expansions including reopenings;
    the goal is not counted as an expansion, matching the author's convention.
    """
    begin = time.monotonic()
    occupied, costs = _graph_arrays(occupancy, step_costs)
    shape = occupied.shape
    start = _coordinate(start, shape, "start")
    goal = _coordinate(goal, shape, "goal")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    weight = float(weight)
    guidance_weight = float(guidance_weight)
    if not math.isfinite(weight) or weight < 1:
        raise ValueError("weight must be finite and at least one")
    if not math.isfinite(guidance_weight) or guidance_weight < 0:
        raise ValueError("guidance_weight must be finite and nonnegative")
    if max_expansions is not None:
        if isinstance(max_expansions, (bool, np.bool_)) or not isinstance(max_expansions, Integral) or max_expansions < 0:
            raise ValueError("max_expansions must be a nonnegative integer or None")
    if deadline is not None:
        deadline = float(deadline)
        if math.isnan(deadline):
            raise ValueError("deadline must not be NaN")

    incumbent = None
    upper_bound = math.inf
    if incumbent_path is not None:
        incumbent, upper_bound = _validated_path(occupied, costs, incumbent_path, start, goal)
    reference = []
    if reference_path is not None:
        reference = [_coordinate(point, shape, "reference point") for point in reference_path]
        if any(occupied[point] for point in reference):
            raise ValueError("reference points must be free voxels")
    if method == "reference_guided" and not reference:
        raise ValueError("reference_guided requires nonempty reference_path")

    result = dict(success=False, failure_reason="unknown", path=None,
                  path_cost=math.inf, path_length=0, steps=0,
                  expanded_nodes=0, generated_nodes=0, reopened_nodes=0,
                  expanded_unique_nodes=0, pruned_nodes=0, runtime=0.0,
                  method=method, termination="unknown", proven_optimal=False,
                  heuristic_min_cost=None,
                  heuristic_weight=weight if method == "weighted_astar" else 1.0,
                  guidance_weight=guidance_weight if method == "reference_guided" else 0.0,
                  reference_points=len(reference), incumbent_validated=incumbent is not None,
                  incumbent_cost=upper_bound if incumbent is not None else None,
                  incumbent_used=False, fallback_used=False, suboptimality_bound=None,
                  tie_break="larger_true_g_then_flat_voxel_id")

    def finish(reason, path=None, *, optimal=False, used_incumbent=False):
        result["termination"] = reason
        if path is None:
            result["failure_reason"] = reason
        else:
            points, fee = _validated_path(occupied, costs, path, start, goal)
            bound = 1.0 if optimal else (weight if method == "weighted_astar" else None)
            result.update(success=True, failure_reason=None, path=points, path_cost=fee,
                          path_length=len(points), steps=len(points) - 1,
                          proven_optimal=optimal, incumbent_used=used_incumbent,
                          suboptimality_bound=bound)
        result["runtime"] = time.monotonic() - begin
        return result

    if occupied[start]:
        return finish("start_occupied")
    if occupied[goal]:
        return finish("goal_occupied")
    minimum = float(np.min(costs[~occupied]))
    result["heuristic_min_cost"] = minimum
    if deadline is not None and time.monotonic() >= deadline:
        return finish("deadline")
    if start == goal:
        return finish("goal_reached", [start], optimal=True)

    # The anchor lower bound is shared even when another queue priority is used.
    manhattan = (np.abs(np.arange(shape[0]) - goal[0])[:, None, None]
                 + np.abs(np.arange(shape[1]) - goal[1])[None, :, None]
                 + np.abs(np.arange(shape[2]) - goal[2])[None, None, :])
    lower_h = (minimum * manhattan).ravel()
    if method == "weighted_astar":
        priority_h = weight * lower_h
    elif method == "reference_guided" and guidance_weight:
        distance_seeds = np.ones(shape, dtype=bool)
        for point in reference:
            distance_seeds[point] = False
        priority_h = lower_h + guidance_weight * distance_transform_edt(distance_seeds).ravel()
    else:
        priority_h = lower_h
    optimal_priority = (method == "astar" or
                        (method == "weighted_astar" and weight == 1.0) or
                        (method == "reference_guided" and guidance_weight == 0.0))

    ny, nz = shape[1:]
    yz = ny * nz

    def node_id(point):
        return point[0] * yz + point[1] * nz + point[2]

    start_id, goal_id = node_id(start), node_id(goal)
    # A global lower-bound equality is already an optimality certificate.
    if incumbent is not None and float(lower_h[start_id]) >= upper_bound:
        return finish("incumbent_proven_optimal", incumbent, optimal=True, used_incumbent=True)
    blocked = occupied.ravel()
    entering = costs.ravel()
    g_score = np.full(occupied.size, math.inf, dtype=np.float64)
    processed_g = np.full(occupied.size, math.inf, dtype=np.float64)
    parent = np.full(occupied.size, -1, dtype=np.int64)
    g_score[start_id] = 0.0
    open_heap = [(float(priority_h[start_id]), -0.0, start_id)]

    def reconstructed(current):
        backwards = []
        while True:
            x, remainder = divmod(current, yz)
            y, z = divmod(remainder, nz)
            backwards.append((x, y, z))
            if current == start_id:
                break
            current = int(parent[current])
            if current < 0 or len(backwards) > occupied.size:
                raise AssertionError("search parent chain is invalid")
        return backwards[::-1]

    while open_heap:
        if deadline is not None and time.monotonic() >= deadline:
            return finish("deadline")
        _, negative_g, current = heapq.heappop(open_heap)
        current_g = -negative_g
        if current_g != g_score[current] or current_g >= processed_g[current]:
            continue
        anchor = current_g + float(lower_h[current])
        if optimal_priority and incumbent is not None and anchor >= upper_bound:
            return finish("incumbent_proven_optimal", incumbent, optimal=True, used_incumbent=True)
        if current == goal_id:
            return finish("goal_reached", reconstructed(current), optimal=optimal_priority)
        if max_expansions is not None and result["expanded_nodes"] >= max_expansions:
            return finish("max_expansions")
        if math.isfinite(float(processed_g[current])):
            result["reopened_nodes"] += 1
        else:
            result["expanded_unique_nodes"] += 1
        processed_g[current] = current_g
        result["expanded_nodes"] += 1
        x, remainder = divmod(current, yz)
        y, z = divmod(remainder, nz)
        neighbors = []
        if x: neighbors.append(current - yz)
        if x + 1 < shape[0]: neighbors.append(current + yz)
        if y: neighbors.append(current - nz)
        if y + 1 < ny: neighbors.append(current + nz)
        if z: neighbors.append(current - 1)
        if z + 1 < nz: neighbors.append(current + 1)
        for neighbor in neighbors:
            if blocked[neighbor]:
                continue
            candidate = current_g + float(entering[neighbor])
            if candidate >= g_score[neighbor]:
                continue
            anchor = candidate + float(lower_h[neighbor])
            # Approximate first-goal methods retain equal-cost goal candidates.
            prune = anchor >= upper_bound if optimal_priority else anchor > upper_bound
            if incumbent is not None and prune:
                result["pruned_nodes"] += 1
                continue
            g_score[neighbor] = candidate
            parent[neighbor] = current
            priority = candidate + float(priority_h[neighbor])
            heapq.heappush(open_heap, (priority, -candidate, neighbor))
            result["generated_nodes"] += 1
    if incumbent is not None:
        return finish("incumbent_proven_optimal", incumbent, optimal=True, used_incumbent=True)
    return finish("open_exhausted")
