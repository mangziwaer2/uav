"""Causal map predictions and searches that have no reference to a true world."""
from dataclasses import dataclass
import heapq
import math
import time

import numpy as np

from .city_replan_trigger import ENTERING_COSTS
from .io import digest


def fees(risk):
    values = np.asarray(risk, dtype=float)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError('risk must be finite and in [0,1]')
    return ENTERING_COSTS[np.minimum((values * 5).astype(int), 4)]


@dataclass(frozen=True)
class Prediction:
    issued_s: int
    observed_s: float
    latest: np.ndarray
    slope: np.ndarray
    frame_times: tuple
    frame_hashes: tuple
    horizon_s: float = 15.

    def points(self, points, times):
        points = np.asarray(points)
        if points.ndim != 2 or points.shape[1] != 3 or not np.issubdtype(points.dtype, np.integer):
            raise ValueError('integer voxel coordinates required')
        if np.any(points < 0) or np.any(points >= self.latest.shape):
            raise ValueError('point outside observed map')
        times = np.broadcast_to(np.asarray(times, dtype=float), (len(points),))
        if not np.isfinite(times).all() or np.any(times < self.observed_s):
            raise ValueError('prediction times must follow the latest observed frame')
        index = tuple(points.T)
        offset = np.minimum(times - self.observed_s, self.horizon_s)
        return np.clip(self.latest[index] + self.slope[index] * offset, 0., 1.)

    def route_cost(self, path, starttime):
        points = np.asarray(path[1:], dtype=int).reshape(-1, 3)
        return float(fees(self.points(points, starttime + np.arange(1, len(path)))).sum())

    def metadata(self):
        return dict(issued_s=self.issued_s, latest_observed_s=self.observed_s,
                    frame_times=list(self.frame_times), frame_hashes=list(self.frame_hashes),
                    horizon_s=self.horizon_s, extrapolation='per-voxel least-squares slope; anchored at latest; capped horizon',
                    sha256=digest(dict(times=self.frame_times, frames=self.frame_hashes,
                                       horizon_s=self.horizon_s, issued_s=self.issued_s)))


def predict(times, frames, now, *, horizon_s=15.):
    times = np.asarray(times, dtype=float)
    values = np.array(frames, dtype=float, copy=True)
    if (times.shape != (4,) or values.ndim != 4 or values.shape[0] != 4
            or not np.isfinite(times).all() or not np.all(np.diff(times) > 0)
            or times[-1] > now or not math.isfinite(float(now))
            or not math.isfinite(horizon_s) or horizon_s < 0):
        raise ValueError('four ordered, already published 3D frames required')
    fees(values)
    centered = times - times.mean()
    slope = np.tensordot(centered, values, axes=(0, 0)) / float(centered @ centered)
    latest = values[-1].copy()
    latest.flags.writeable = slope.flags.writeable = False
    return Prediction(int(now), float(times[-1]), latest, slope, tuple(times),
                      tuple(digest(np.ascontiguousarray(v, dtype=np.float32).tobytes()) for v in values), horizon_s)


def time_search(occupancy, prediction, start, goal, starttime, *, equal_steps=None,
                max_steps=400, max_expansions=50000, deadline=math.inf):
    """A* on (voxel, elapsed), or monotone equal-time paths with one label per voxel.

    The global minimum entering fee is valid over the entire prediction horizon.
    The equal-time restriction is exact only for Manhattan-length segments.
    """
    began = time.monotonic()
    occupied = np.asarray(occupancy, dtype=bool)
    start, goal = tuple(start), tuple(goal)
    result = dict(success=False, path=None, failure_reason=None, expanded_nodes=0,
                  generated_nodes=0, runtime=0., method='equal_time' if equal_steps is not None else 'time_astar')

    def finish(reason, path=None):
        result.update(success=path is not None, failure_reason=None if path is not None else reason,
                      termination=reason, path=path, runtime=time.monotonic() - began)
        if path is not None:
            result['predicted_cost'] = prediction.route_cost(path, starttime)
        return result

    if occupied.shape != prediction.latest.shape or occupied.ndim != 3:
        raise ValueError('observed map and occupancy shape differ')
    for point in (start, goal):
        if len(point) != 3 or any(type(x) not in (int, np.int64, np.int32) for x in point):
            raise ValueError('integer search endpoints required')
        if any(x < 0 or x >= occupied.shape[i] for i, x in enumerate(point)):
            raise ValueError('search endpoint outside map')
    if occupied[start] or occupied[goal]:
        return finish('occupied_endpoint')
    distance = lambda v: sum(abs(a - b) for a, b in zip(v, goal))
    if equal_steps is not None and equal_steps != distance(start):
        return finish('not_manhattan_length')
    limit = max_steps if equal_steps is None else min(max_steps, equal_steps)
    first = (start, 0)
    costs = {first: 0.}
    parents = {}
    queue = [(float(ENTERING_COSTS[0]) * distance(start), 0., start, 0)]
    while queue:
        if time.monotonic() >= deadline:
            return finish('deadline')
        _, negative_g, point, elapsed = heapq.heappop(queue)
        key, g = (point, elapsed), -negative_g
        if g != costs.get(key):
            continue
        if point == goal:
            path = [point]
            while key != first:
                key = parents[key]
                path.append(key[0])
            return finish('goal_reached', path[::-1])
        if result['expanded_nodes'] >= max_expansions:
            return finish('max_expansions')
        result['expanded_nodes'] += 1
        if elapsed + distance(point) > limit or elapsed >= limit:
            continue
        neighbors = []
        for axis in range(3):
            for shift in (-1, 1):
                v = list(point)
                v[axis] += shift
                v = tuple(v)
                if not 0 <= v[axis] < occupied.shape[axis] or occupied[v]:
                    continue
                if equal_steps is not None and distance(v) != distance(point) - 1:
                    continue
                if elapsed + 1 + distance(v) <= limit:
                    neighbors.append(v)
        if not neighbors:
            continue
        edge_fees = fees(prediction.points(np.asarray(neighbors, dtype=int), starttime + elapsed + 1))
        for v, fee in zip(neighbors, edge_fees):
            candidate = g + float(fee)
            next_key = (v, elapsed + 1)
            if candidate < costs.get(next_key, math.inf):
                costs[next_key] = candidate
                parents[next_key] = key
                heapq.heappush(queue, (candidate + float(ENTERING_COSTS[0]) * distance(v),
                                      -candidate, v, elapsed + 1))
                result['generated_nodes'] += 1
    return finish('no_path_within_step_limit')


def public_packet(occupancy, times, frames, start, goal, reference):
    """Text map representation, derived only from observed frames and public geometry."""
    began = time.monotonic()
    occupied = np.asarray(occupancy, dtype=bool)
    layers = sorted(set((start[2], goal[2], (start[2] + goal[2]) // 2)))
    block = 12
    views = []
    for t, frame in zip(times, frames):
        layer_views = []
        for z in layers:
            rows = []
            for y in range(0, occupied.shape[1], block):
                row = []
                for x in range(0, occupied.shape[0], block):
                    free = ~occupied[x:x + block, y:y + block, z]
                    values = frame[x:x + block, y:y + block, z][free]
                    row.append(round(float(values.max()), 3) if len(values) else None)
                rows.append(row)
            layer_views.append(dict(z_voxel=z, block_free_risk_max=rows))
        views.append(dict(sample_time_s=int(t), received_time_s=int(t), layers=layer_views))
    # The same geometry-derived reference is available to every comparator.
    reference_rows = []
    for k in sorted(set(range(0, len(reference), 10)) | {len(reference) - 1}):
        v = reference[k]
        reference_rows.append(dict(step=k, voxel=list(v),
                                   observed_risks=[round(float(f[tuple(v)]), 3) for f in frames]))
    packet = dict(schema='uav.recent_maps.public.v1', observation_time_s=0, voxel_m=5,
                  action_seconds=1, shape=list(occupied.shape), start=list(start), goal=list(goal),
                  axes='rows increase y, columns increase x; each cell spans 12x12 horizontal voxels',
                  map_statistic='maximum observed risk among free voxels in each block at the stated height',
                  risk_range=[0, 1], map_frames=views, reference_route_samples=reference_rows,
                  reference_route_steps=len(reference) - 1,
                  reference_kind='common legal snapshot A* route from the latest observed frame',
                  budget=dict(flight_steps=400, per_flight_wall_s=60, per_search_wall_s=30,
                              max_expansions_per_search=50000, model_calls=1),
                  choices=public_policy_choices())
    return packet, time.monotonic() - began


def compile_policy(value):
    expected = {'order', 'cooldown_s', 'window_steps', 'max_searches_per_event', 'trigger'}
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError('policy fields differ from public schema')
    allowed = public_policy_choices()
    for key, choices in allowed.items():
        if value[key] not in choices or (key != 'order' and isinstance(value[key], bool)):
            raise ValueError('invalid policy choice: ' + key)
        if key in ('cooldown_s', 'window_steps', 'max_searches_per_event') and type(value[key]) is not int:
            raise ValueError('integer policy choice required: ' + key)
    return dict(value)


def public_policy_choices():
    return dict(order=[['REUSE', 'EQUAL_TIME', 'GLOBAL_TIME_ASTAR'],
                       ['REUSE', 'GLOBAL_TIME_ASTAR'], ['REUSE', 'EQUAL_TIME']],
                cooldown_s=[10, 15, 20], window_steps=[10, 20],
                max_searches_per_event=[1, 2], trigger=['route_change', 'route_change_or_arrival'])


def rule_policy(packet):
    # Use the identical observed reference samples that the model receives.
    changed = sum(abs(p['observed_risks'][-1] - p['observed_risks'][0]) >= .05
                  for p in packet['reference_route_samples'])
    return compile_policy(dict(order=['REUSE', 'EQUAL_TIME', 'GLOBAL_TIME_ASTAR'],
                               cooldown_s=15, window_steps=20 if changed else 10,
                               max_searches_per_event=2, trigger='route_change_or_arrival'))
