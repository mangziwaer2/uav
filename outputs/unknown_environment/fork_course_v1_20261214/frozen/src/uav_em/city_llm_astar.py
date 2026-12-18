"""Meng et al. LLM-A* Algorithm 1 adapted to the urban six-neighbor graph.

Source: Findings of EMNLP 2024, DOI 10.18653/v1/2024.findings-emnlp.60.
The supplied waypoint list plays the role of the paper's LLM output T.  This
module performs one search, not separate searches through mandatory waypoints.
Its real entering costs come unchanged from ``step_costs``.  The extra
``cost(target,node)`` is Euclidean geometric distance in voxel coordinates,
an explicit adaptation from the paper's planning domain.

Algorithm 1 leaves initialization ambiguous: T must contain start, and t starts
at T_start, although target advancement occurs when a *neighbor* equals t.  We
normalize T to [start, valid intermediates, goal] and initialize t to the first
point after start, treating start as already completed.  All other target
changes occur on neighbor generation, before the CLOSED/obstacle rejection,
and rebuild every live OPEN priority.  CLOSED nodes are never reopened.

The extra guide is generally inadmissible.  This implementation claims no
optimality or suboptimality bound for ``mode='llm_astar'``.
"""
from __future__ import annotations

import heapq
import math
from numbers import Integral
import time

import numpy as np


INITIALIZATION = ("Normalize to [start, valid intermediates, goal]; start is already "
                  "completed, so target is the first point after start. This resolves "
                  "the paper pseudocode T_start initialization ambiguity.")


def _coordinate(value, shape):
    try:
        point = tuple(value)
    except TypeError as exc:
        raise ValueError("coordinate must contain three integers") from exc
    if len(point) != 3 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) for v in point):
        raise ValueError("coordinate must contain three integers")
    point = tuple(int(v) for v in point)
    if any(v < 0 or v >= size for v, size in zip(point, shape)):
        raise ValueError("coordinate is outside the grid")
    return point


def _clean_targets(waypoints, occupied, start, goal):
    if waypoints is None:
        waypoints = []
    try:
        supplied = list(waypoints)
    except TypeError as exc:
        raise ValueError("waypoints must be an iterable or None") from exc
    intermediates = []
    removed = []
    endpoint_entries = 0
    duplicates = 0
    for index, value in enumerate(supplied):
        try:
            point = _coordinate(value, occupied.shape)
        except (ValueError, TypeError) as exc:
            removed.append(dict(input_index=index, reason="invalid_coordinate", detail=str(exc)))
            continue
        if occupied[point]:
            removed.append(dict(input_index=index, reason="occupied", coordinate=list(point)))
            continue
        if point in (start, goal):
            endpoint_entries += 1
            continue
        if intermediates and intermediates[-1] == point:
            duplicates += 1
            continue
        intermediates.append(point)
    targets = [start] + intermediates + ([goal] if start != goal else [])
    return targets, dict(supplied_waypoint_count=len(supplied), removed_waypoints=removed,
                         removed_waypoint_count=len(removed),
                         normalized_endpoint_entries=endpoint_entries,
                         consecutive_duplicates_removed=duplicates,
                         endpoints_normalized=True,
                         target_initialization=INITIALIZATION)


def search(occupancy, step_costs, start, goal, waypoints=None, deadline=None,
           base_heuristic="euclidean", *, mode="llm_astar"):
    """Run paper-style soft waypoint guidance or an identical-structure A*.

    ``deadline`` is an absolute ``time.monotonic()`` deadline.  Exhaustion returns
    failure with no route or fallback.  ``mode='astar'`` omits the target term
    and target switches but otherwise shares data structures and tie-breaking.
    Euclidean ``h`` is unscaled as in the requested paper adaptation.  It is
    consistent when every free entering cost is at least one; when costs are
    below one, an A* success is not labelled proven optimal.  Optional ``zero``
    provides a Dijkstra control; no other heuristic is silently substituted.
    """
    began = time.monotonic()
    occupied = np.asarray(occupancy)
    if occupied.ndim != 3 or any(n == 0 for n in occupied.shape) or not np.all((occupied == 0) | (occupied == 1)):
        raise ValueError("occupancy must be a nonempty 3D zero/one array")
    occupied = occupied.astype(bool, copy=False)
    if np.iscomplexobj(step_costs):
        raise ValueError("step costs must be real")
    entering = np.asarray(step_costs, dtype=np.float64)
    if entering.shape != occupied.shape:
        raise ValueError("step costs and occupancy must have the same shape")
    if not np.isfinite(entering[~occupied]).all() or np.any(entering[~occupied] <= 0):
        raise ValueError("free entering costs must be finite and strictly positive")
    start, goal = _coordinate(start, occupied.shape), _coordinate(goal, occupied.shape)
    if mode not in ("llm_astar", "astar"):
        raise ValueError("mode must be 'llm_astar' or 'astar'")
    if base_heuristic not in ("euclidean", "zero"):
        raise ValueError("base_heuristic must be 'euclidean' or 'zero'")
    if deadline is not None:
        deadline = float(deadline)
        if math.isnan(deadline):
            raise ValueError("deadline must not be NaN")
    targets, cleaning = _clean_targets(waypoints, occupied, start, goal)
    result = dict(success=False, failure_reason="unknown", path=None, path_cost=math.inf,
                  path_length=0, steps=0, expanded_nodes=0, generated_nodes=0,
                  reopened_nodes=0, expanded_unique_nodes=0, runtime=0., termination="unknown",
                  method="meng_llm_astar" if mode == "llm_astar" else "matched_astar",
                  mode=mode, base_heuristic=base_heuristic, heuristic_weight=1.,
                  guide_distance="euclidean_voxels", target_sequence=[list(p) for p in targets],
                  initial_target=list(targets[1] if len(targets) > 1 else goal),
                  target_switches=[], target_switch_count=0, reprioritized_nodes=0,
                  reprioritizations=0, maximum_open_nodes=0, closed_not_reopened=True,
                  proven_optimal=False, suboptimality_bound=None, fallback_used=False,
                  tie_break="larger_true_g_then_flat_voxel_id", **cleaning)

    def expired():
        return deadline is not None and time.monotonic() >= deadline

    def finish(reason, path=None):
        result["termination"] = reason
        if path is None:
            result["failure_reason"] = reason
        else:
            if path[0] != start or path[-1] != goal or any(occupied[p] for p in path):
                raise AssertionError("reconstructed path has invalid endpoints/occupancy")
            if any(sum(abs(a - b) for a, b in zip(u, v)) != 1 for u, v in zip(path, path[1:])):
                raise AssertionError("reconstructed path violates six-neighbor moves")
            if expired():
                result.update(failure_reason="deadline", termination="deadline")
            else:
                minimum = float(entering[~occupied].min())
                exact_control = mode == "astar" and (base_heuristic == "zero" or minimum >= 1.)
                result.update(success=True, failure_reason=None, path=path,
                              path_cost=sum(float(entering[p]) for p in path[1:]),
                              path_length=len(path), steps=len(path) - 1,
                              proven_optimal=exact_control,
                              suboptimality_bound=1. if exact_control else None)
        result["target_switch_count"] = len(result["target_switches"])
        result["runtime"] = time.monotonic() - began
        return result

    if expired():
        return finish("deadline")
    if occupied[start]:
        return finish("start_occupied")
    if occupied[goal]:
        return finish("goal_occupied")
    if start == goal:
        return finish("goal_reached", [start])

    nx, ny, nz = occupied.shape
    yz = ny * nz
    size = occupied.size

    def identifier(point):
        return point[0] * yz + point[1] * nz + point[2]

    def coordinate(node):
        x, remainder = divmod(node, yz)
        y, z = divmod(remainder, nz)
        return x, y, z

    start_id, goal_id = identifier(start), identifier(goal)
    target_index = 1
    target_id = identifier(targets[target_index])
    grid_coordinates = np.indices(occupied.shape, dtype=np.float64)

    def distances(point):
        return np.sqrt(sum((axis - point[i]) ** 2 for i, axis in enumerate(grid_coordinates))).ravel()

    heuristic = distances(goal) if base_heuristic == "euclidean" else np.zeros(size, dtype=np.float64)
    guidance = distances(targets[target_index]) if mode == "llm_astar" else np.zeros(size, dtype=np.float64)
    g = np.full(size, math.inf, dtype=np.float64)
    parents = np.full(size, -1, dtype=np.int64)
    closed = np.zeros(size, dtype=bool)
    opened = np.zeros(size, dtype=bool)
    blocked, fees = occupied.ravel(), entering.ravel()
    g[start_id] = 0.
    opened[start_id] = True
    # Algorithm 1 initializes start with h(start), before applying its target term.
    heap = [(float(heuristic[start_id]), -0., start_id)]
    open_count = 1
    result["maximum_open_nodes"] = 1

    def reconstruct(node):
        backwards = []
        while True:
            backwards.append(coordinate(node))
            if node == start_id:
                break
            node = int(parents[node])
            if node < 0 or len(backwards) > size:
                raise AssertionError("invalid parent chain")
        return backwards[::-1]

    while heap:
        if expired():
            return finish("deadline")
        _, negative_g, current = heapq.heappop(heap)
        current_g = -negative_g
        if closed[current] or not opened[current] or current_g != g[current]:
            continue
        if current == goal_id:
            return finish("goal_reached", reconstruct(current))
        opened[current] = False
        open_count -= 1
        closed[current] = True
        result["expanded_nodes"] += 1
        result["expanded_unique_nodes"] += 1
        x, y, z = coordinate(current)
        neighbors = []
        if x: neighbors.append(current - yz)
        if x + 1 < nx: neighbors.append(current + yz)
        if y: neighbors.append(current - nz)
        if y + 1 < ny: neighbors.append(current + nz)
        if z: neighbors.append(current - 1)
        if z + 1 < nz: neighbors.append(current + 1)
        for neighbor in neighbors:
            if expired():
                return finish("deadline")
            # Preserve Algorithm 1 lines 10--14: target advancement precedes
            # rejection of neighbors already in CLOSED or inside obstacles.
            if mode == "llm_astar" and neighbor == target_id and target_id != goal_id:
                previous = targets[target_index]
                target_index += 1
                target_id = identifier(targets[target_index])
                guidance = distances(targets[target_index])
                live = np.flatnonzero(opened)
                heap = [(float(g[node] + heuristic[node] + guidance[node]), -float(g[node]), int(node))
                        for node in live]
                heapq.heapify(heap)
                result["reprioritized_nodes"] += len(live)
                result["reprioritizations"] += 1
                result["target_switches"].append(dict(
                    from_target=list(previous), to_target=list(targets[target_index]),
                    generated_neighbor=list(coordinate(neighbor)),
                    expanding_node=list(coordinate(current)),
                    expanded_nodes=result["expanded_nodes"],
                    neighbor_was_closed=bool(closed[neighbor]),
                    live_open_nodes=len(live), target_index=target_index))
                if expired():
                    return finish("deadline")
            if closed[neighbor] or blocked[neighbor]:
                continue
            proposed = current_g + float(fees[neighbor])
            if opened[neighbor] and proposed >= g[neighbor]:
                continue
            parents[neighbor] = current
            g[neighbor] = proposed
            priority = proposed + float(heuristic[neighbor]) + float(guidance[neighbor])
            heapq.heappush(heap, (priority, -proposed, neighbor))
            result["generated_nodes"] += 1
            if not opened[neighbor]:
                opened[neighbor] = True
                open_count += 1
                result["maximum_open_nodes"] = max(result["maximum_open_nodes"], open_count)
    return finish("open_exhausted")
