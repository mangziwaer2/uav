"""Independent formula audit and Chinese reports for six completed city flights.

No planning, actor call or flight execution occurs here. The added source is
evaluated directly from the nested saved base parameters and linear-motion
formula, independently of the execution wrapper.
"""
from __future__ import annotations

import csv
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
from PIL import Image

from .io import ROOT, atomic, digest, read, utc


CASES = ('development', 'validation')
CASE_LABELS = dict(development='开发案例', validation='固定案例二')
METHODS = ('snapshot_once', 'snapshot_periodic', 'snapshot_event')
LABELS = dict(snapshot_once='仅初次搜索', snapshot_periodic='每10步重规划', snapshot_event='余程事件重规划')
NUMERIC_FIELDS = ('search_calls', 'replanning_calls', 'expanded_nodes', 'flight_steps',
                  'flight_seconds', 'distance_m', 'path_cost', 'planner_runtime_s', 'planning_pipeline_s')
EXPONENTS = np.array([-.5, 0., .5, 1., 1.5], dtype=np.float32)
FEES = 1. + np.exp(EXPONENTS).astype(np.float64)


def _fees(risk):
    levels = np.minimum((np.asarray(risk, dtype=np.float64) * 5).astype(int), 4)
    return FEES[levels]


class _Formula:
    """Direct saved-formula evaluation; never reconstruct a legacy paper world."""

    def __init__(self, model):
        base = model['base_model']
        self.shape = tuple(base['shape'])
        self.components = base['components']
        self.schedules = base['schedules']
        self.scale = float(base['scale'])
        self.source = model['source']

    def center(self, times):
        return (np.asarray(self.source['center0'], dtype=float)
                + np.asarray(times, dtype=float)[..., None]
                * np.asarray(self.source['velocity_voxels_s'], dtype=float))

    def points(self, points, times, *, base_only=False):
        points = np.asarray(points, dtype=np.float64)
        times = np.broadcast_to(np.asarray(times, dtype=np.float64), points.shape[:-1])
        values = np.zeros(points.shape[:-1], dtype=np.float64)
        for component, schedule in zip(self.components, self.schedules):
            center = (np.asarray(component['center'])
                      + np.sin(2. * np.pi * times / schedule['motion_period_s'])[..., None]
                      * np.asarray(schedule['displacement']))
            radius = component['radius'] * (1. + schedule['radius_direction']
                     * schedule['radius_fraction'] * np.sin(2. * np.pi * times / schedule['radius_period_s']))
            amplitude = component['intensity'] * (1. + schedule['amplitude_direction']
                        * schedule['amplitude_fraction'] * np.sin(2. * np.pi * times / schedule['amplitude_period_s']))
            squared = sum((points[..., i] - center[..., i]) ** 2 for i in range(3))
            values += amplitude * np.exp(-squared / (2. * radius ** 2))
        if not base_only:
            center = self.center(times)
            squared = sum((points[..., i] - center[..., i]) ** 2 for i in range(3))
            values += self.source['intensity'] * np.exp(-squared / (2. * self.source['radius_voxels'] ** 2))
        return np.clip(values / self.scale, 0., 1.).astype(np.float32)

    def field(self, time_s, *, base_only=False):
        points = np.moveaxis(np.indices(self.shape, dtype=np.float64), 0, -1)
        return self.points(points, time_s, base_only=base_only)


def _load_completed(out):
    numerical = out / 'numerical_completed.json'
    rendered = out / 'render_completed.json'
    if not numerical.is_file() or not rendered.is_file():
        raise ValueError('Report requires numerical_completed groups=6 and render_completed; partial results are not read')
    completion, render_completion = read(numerical), read(rendered)
    if completion.get('groups') != 6 or render_completion.get('flight_replays') != 6:
        raise ValueError('All six numerical groups and six rendered flights must be complete')
    with (out / 'metrics.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'case', 'method', 'success', 'failure_reason', *NUMERIC_FIELDS}
        if not required <= set(reader.fieldnames or []):
            raise ValueError('metrics.csv has an unexpected schema')
        records = list(reader)
    if len(records) != 6 or {(r['case'], r['method']) for r in records} != {(c, m) for c in CASES for m in METHODS}:
        raise ValueError('Expected exactly two cases and three methods')
    rows, flights = {}, {}
    for record in records:
        if record['success'] not in ('True', 'False'):
            raise ValueError('Invalid success flag in metrics')
        row = dict(record, success=record['success'] == 'True')
        for field in NUMERIC_FIELDS:
            value = float(record[field])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'Invalid metric: {field}')
            row[field] = value
        key = row['case'], row['method']
        rows[key] = row
        flights[key] = read(out / row['case'] / (row['method'] + '.json'))
    return completion, render_completion, read(out / 'registration.json'), rows, flights


def _same(a, b):
    if a is None or b is None or isinstance(a, (str, bool)) or isinstance(b, (str, bool)):
        return a == b
    return bool(np.allclose(a, b, rtol=1e-10, atol=1e-10))


def _check(checks, name, passed, **details):
    checks.append(dict(name=name, passed=bool(passed), **details))


def _source_construction(path, scale):
    path = np.asarray(path, dtype=float)
    k = (len(path) - 1) // 2
    tangent = path[min(k + 8, len(path) - 1)] - path[max(k - 8, 0)]
    if np.linalg.norm(tangent[:2]) == 0:
        tangent = path[-1] - path[0]
    normal = np.array([-tangent[1], tangent[0], 0.]) / np.linalg.norm(tangent[:2])
    velocity = .2 * normal
    return dict(center0=path[k] - velocity * k, velocity_voxels_s=velocity,
                crossing_point=path[k], crossing_time_s=float(k),
                radius_voxels=5., intensity=1.1 * scale)


def _event(formula, flight, event):
    step = event['step']
    plan = next(p for p in flight['plans'] if p['step'] == event['plan_step'])
    elapsed = step - plan['step']
    suffix = np.asarray(plan['path'][elapsed + 1:], dtype=int).reshape(-1, 3)
    now = formula.points(suffix, float(step))
    old = np.asarray(plan['adopted_snapshot_risk'][elapsed + 1:], dtype=float)
    old_levels = np.minimum((old * 5).astype(int), 4)
    new_levels = np.minimum((now.astype(float) * 5).astype(int), 4)
    baseline = float(FEES[old_levels].sum())
    current = float(FEES[new_levels].sum())
    increase = current - baseline
    cost_threshold = max(4., baseline * .05)
    bin_threshold = max(3, math.ceil(.08 * len(suffix)))
    worsened = int(np.count_nonzero(new_levels > old_levels))
    cost_hit, bins_hit = increase >= cost_threshold, worsened >= bin_threshold
    candidate = cost_hit or bins_hit
    cooldown = elapsed < 15
    reason = ('remaining_cost_and_risk_bins_deteriorated' if cost_hit and bins_hit else
              'remaining_cost_deteriorated' if cost_hit else
              'remaining_risk_bins_deteriorated' if bins_hit else
              'risk_decreased_only' if np.any(now < old) and not np.any(now > old) else
              'change_below_threshold' if np.any(now != old) else 'unchanged')
    if candidate and cooldown:
        reason = 'cooldown'
    if not len(suffix):
        candidate, reason = True, 'route_exhausted'
    return dict(remaining_points=len(suffix), baseline_remaining_cost=baseline,
                current_remaining_cost=current, cost_change=increase, cost_threshold=cost_threshold,
                worsened_bin_points=worsened, bin_threshold=bin_threshold,
                cost_threshold_exceeded=cost_hit, bin_threshold_exceeded=bins_hit,
                cooldown=cooldown, should_replan=bool(candidate and (not cooldown or not len(suffix))),
                reason=reason)


def _audit_flight(case, method, occupancy, start, goal, formula, row, flight, checks):
    prefix = case + '/' + method
    _check(checks, prefix + '/identity', flight['method'] == method and flight['success'] == row['success'])
    for field in NUMERIC_FIELDS:
        _check(checks, prefix + '/metric/' + field, _same(row[field], flight[field]))
    trajectory = flight['trajectory']
    path = np.asarray([r['voxel'] for r in trajectory], dtype=int)
    times = np.asarray([r['time_s'] for r in trajectory], dtype=float)
    _check(checks, prefix + '/start', np.array_equal(path[0], start))
    _check(checks, prefix + '/goal', not flight['success'] or np.array_equal(path[-1], goal))
    _check(checks, prefix + '/six_neighbor', np.all(abs(np.diff(path, axis=0)).sum(axis=1) == 1))
    in_bounds = np.all(path >= 0) and np.all(path < np.asarray(occupancy.shape))
    _check(checks, prefix + '/collision_free', in_bounds and not occupancy[tuple(path.T)].any())
    _check(checks, prefix + '/time', np.array_equal(times, np.arange(len(path))))
    risks = formula.points(path, times)
    fees = _fees(risks)
    fees[0] = 0.
    _check(checks, prefix + '/actual_arrival_risk', np.array_equal(risks, np.asarray([r['risk'] for r in trajectory], dtype=np.float32)))
    _check(checks, prefix + '/entering_fees', np.allclose(fees, [r['transition_cost'] for r in trajectory], rtol=1e-10, atol=1e-10))
    _check(checks, prefix + '/cumulative_fees', np.allclose(np.cumsum(fees), [r['cumulative_cost'] for r in trajectory], rtol=1e-10, atol=1e-10))
    _check(checks, prefix + '/complete_or_prefix_cost', _same(float(fees.sum()), flight['path_cost']))
    plans = flight['plans']
    _check(checks, prefix + '/count_searches_including_initial', flight['search_calls'] == len(plans))
    _check(checks, prefix + '/count_replans_excluding_initial', flight['replanning_calls'] == max(0, len(plans) - 1))
    _check(checks, prefix + '/count_expansions', flight['expanded_nodes'] == sum(p['expanded_nodes'] for p in plans))
    _check(checks, prefix + '/flight_steps_and_distance', flight['flight_steps'] == len(path) - 1
           and flight['flight_seconds'] == len(path) - 1 and flight['distance_m'] == 5 * (len(path) - 1))
    _check(checks, prefix + '/no_llm', flight.get('llm_calls') == 0)
    for index, plan in enumerate(plans):
        label = prefix + f'/plan{index}'
        snapshot = formula.field(plan['time_s'])
        _check(checks, label + '/snapshot_sha', digest(snapshot.tobytes()) == plan['planning_field_sha256'])
        if not plan['success']:
            continue
        adopted = np.asarray(plan['path'], dtype=int)
        legal = (np.array_equal(adopted[0], path[plan['step']]) and np.array_equal(adopted[-1], goal)
                 and np.all(abs(np.diff(adopted, axis=0)).sum(axis=1) == 1)
                 and np.all(adopted >= 0) and np.all(adopted < np.asarray(occupancy.shape))
                 and not occupancy[tuple(adopted.T)].any())
        _check(checks, label + '/full_path_legality', legal)
        frozen = formula.points(adopted, plan['time_s'])
        _check(checks, label + '/frozen_snapshot_points', np.array_equal(frozen, np.asarray(plan['adopted_snapshot_risk'], dtype=np.float32)))
        _check(checks, label + '/frozen_cost', _same(float(_fees(frozen[1:]).sum()), plan['path_cost']))
        committed = np.asarray(plan['committed_prefix'], dtype=int)
        _check(checks, label + '/executed_prefix', np.array_equal(path[plan['step']:plan['step'] + len(committed)], committed))
    terminal_step = len(path) - 1
    check_stop = terminal_step if flight['success'] else terminal_step + 1
    expected_checks = list(range(5, check_stop, 5)) if method == 'snapshot_event' else []
    _check(checks, prefix + '/check_times', [e['step'] for e in flight['check_events']] == expected_checks)
    for index, event in enumerate(flight['check_events']):
        recomputed = _event(formula, flight, event)
        for field, value in recomputed.items():
            _check(checks, prefix + f'/event{index}/' + field, _same(value, event[field]))
    if method == 'snapshot_once':
        _check(checks, prefix + '/once', len(plans) == 1)
    if method == 'snapshot_periodic':
        _check(checks, prefix + '/periodic', all(p['step'] == 10 * i for i, p in enumerate(plans)))
    if method == 'snapshot_event':
        triggered = [e['step'] for e in flight['check_events'] if e['should_replan']]
        # A final triggering check may precede a budget failure before the next
        # search begins. Do not invent that unexecuted search in a failed run.
        if (not flight['success'] and triggered and triggered[-1] == terminal_step
                and all(p['step'] != terminal_step for p in plans[1:])):
            triggered = triggered[:-1]
        _check(checks, prefix + '/triggered_plan_times', [p['step'] for p in plans[1:]]
               == triggered)


def _audit_render(folder, case, occupancy, flights, checks):
    evidence = read(folder / 'render_verification.json')
    static = evidence['static_geometry']
    _check(checks, case + '/render_occupancy_sha', static['occupancy_sha256'] == digest(occupancy.tobytes()))
    _check(checks, case + '/render_static_asserted', evidence.get('static_geometry_verified_every_frame')
           and evidence.get('fixed_camera') and evidence.get('gif_shared_palette'))
    decoded = {}
    for method in METHODS:
        record = evidence['methods'][method]
        for index, frame in enumerate(record['static_geometry_frames']):
            _check(checks, case + '/' + method + f'/render_frame{index}',
                   all(frame[key] == value for key, value in static.items()))
        expected = record['displayed_indices']
        _check(checks, case + '/' + method + '/last_frame', expected[-1] == len(flights[method]['trajectory']) - 1
               and record['final_frame_time_s'] == flights[method]['trajectory'][-1]['time_s'])
        with Image.open(folder / record['gif']) as gif:
            for index in range(gif.n_frames):
                gif.seek(index)
                gif.load()
            n, loop = gif.n_frames, gif.info.get('loop')
        _check(checks, case + '/' + method + '/gif_decode', n == record['frames_decoded'] == len(expected) and loop == 0)
        with Image.open(folder / record['final_png']) as image:
            image.verify()
        decoded[method] = n
    return decoded


def _audit(out, registration, rows, flights):
    checks, environments = [], {}
    source_root = ROOT / 'outputs' / registration['source_run']
    for filename, sha in registration.get('source_sha256', {}).items():
        _check(checks, 'registered_source/' + filename, digest((ROOT / filename).read_bytes()) == sha)
    for case in CASES:
        folder, source_folder = out / case, source_root / case
        model, original = read(folder / 'risk_model.json'), read(source_folder / 'risk_model.json')
        identity = read(folder / 'scene_identity.json')
        with np.load(folder / 'scene.npz') as saved, np.load(source_folder / 'scene.npz') as old:
            occupancy = saved['occupancy'].copy()
            start, goal = saved['start'].copy(), saved['goal'].copy()
            total_t0, base_t0 = saved['risk_t0'].copy(), old['risk_t0'].copy()
            _check(checks, case + '/source_occupancy_unchanged', np.array_equal(occupancy, old['occupancy']))
            _check(checks, case + '/source_endpoints_unchanged', np.array_equal(start, old['start']) and np.array_equal(goal, old['goal']))
            _check(checks, case + '/voxel_size_unchanged', float(saved['voxel_m']) == float(old['voxel_m']) == 5.)
        _check(checks, case + '/base_model_unchanged', model['base_model'] == original
               and model['base_model_sha256'] == digest(original))
        _check(checks, case + '/geometry_identity_sha', identity['geometry_sha256'] == model['geometry_sha256'] == digest(occupancy.tobytes()))
        _check(checks, case + '/base_t0_identity_sha', identity['base_t0_sha256'] == digest(base_t0.tobytes()))
        formula = _Formula(model)
        recomputed_base = formula.field(0., base_only=True)
        _check(checks, case + '/base_t0_equals_source', np.array_equal(recomputed_base, base_t0))
        _check(checks, case + '/total_t0_formula', np.array_equal(formula.field(0.), total_t0))
        _check(checks, case + '/new_total_t0_changed', not np.array_equal(total_t0, base_t0),
               maximum_change=float(np.max(abs(total_t0 - base_t0))))
        reference = read(folder / 'reference_path.json')
        original_reference_file = ROOT / reference['source_file']
        original_reference = read(original_reference_file)
        original_path = [r['voxel'] for r in original_reference['trajectory']]
        _check(checks, case + '/public_reference_identity', reference['path'] == original_path
               and reference['source_sha256'] == digest(original_reference_file.read_bytes()))
        reconstructed = _source_construction(reference['path'], formula.scale)
        for key, value in reconstructed.items():
            _check(checks, case + '/source_construction/' + key, _same(value, model['source'][key]))
        source = model['source']
        _check(checks, case + '/source_sigma_peak_speed', _same(source['radius_voxels'], 5.)
               and _same(source['intensity'] / formula.scale, 1.1)
               and _same(np.linalg.norm(source['velocity_voxels_s']) * 5., 1.)
               and source.get('t_start') == 0.)
        # Compare the execution wrapper at several times and pointwise times,
        # including an exterior source center, against the direct audit formula.
        from .city_visible_dynamics import VisibleDynamicRisk
        from .city_moving_source import MovingSourceRisk
        base = model['base_model']
        actual_world = MovingSourceRisk(VisibleDynamicRisk(base['shape'], base['components'], base['schedules'], base['scale']), source)
        points = np.asarray([start, goal, (np.asarray(formula.shape) - 1) // 2], dtype=int)
        for t in (0., 40., 80., 120., 160.):
            parameters = actual_world.parameters(t)[-1]
            _check(checks, case + f'/source_center_t{t:g}', np.array_equal(parameters[0], formula.center(t))
                   and parameters[1] == 5. and _same(parameters[2], source['intensity']))
            _check(checks, case + f'/field_formula_t{t:g}', np.array_equal(actual_world.field(t), formula.field(t)))
            _check(checks, case + f'/point_formula_t{t:g}', np.array_equal(actual_world.points(points, t), formula.points(points, t)))
        _check(checks, case + '/different_times_points', np.array_equal(actual_world.points(points, [0., 80., 160.]), formula.points(points, [0., 80., 160.])))
        centers_before = actual_world.parameters(80.)[-1][0].copy()
        for method in METHODS:
            path = np.asarray([r['voxel'] for r in flights[case, method]['trajectory']], dtype=int)
            actual_world.points(path, np.arange(len(path)))
            _audit_flight(case, method, occupancy, start, goal, formula, rows[case, method], flights[case, method], checks)
        _check(checks, case + '/source_does_not_follow_uav', np.array_equal(centers_before, actual_world.parameters(80.)[-1][0]))
        decoded = _audit_render(folder, case, occupancy, {m: flights[case, m] for m in METHODS}, checks)
        environments[case] = dict(formula=formula, occupancy=occupancy, reference=reference['path'],
                                  original_reference=original_reference, source=source, gif_decoded=decoded,
                                  source_scene_sha256=digest((source_folder / 'scene.npz').read_bytes()),
                                  base_t0_max_error=float(np.max(abs(recomputed_base - base_t0))),
                                  total_t0_max_change=float(np.max(abs(total_t0 - base_t0))))
    return checks, environments


def _physical(points):
    return (np.asarray(points, dtype=float) + .5) * 5.


def _source_evolution(out, environments):
    fig, axes = plt.subplots(2, 5, figsize=(18, 7.8))
    for row, case in enumerate(CASES):
        env = environments[case]
        formula, occupancy = env['formula'], env['occupancy']
        extent = (0, occupancy.shape[0] * 5, 0, occupancy.shape[1] * 5)
        motion = _physical(formula.center(np.arange(0., 161., 10.)))
        heights = occupancy.sum(axis=2)
        for ax, t in zip(axes[row], (0., 40., 80., 120., 160.)):
            ax.imshow(formula.field(t).max(axis=2).T, origin='lower', extent=extent,
                       cmap='turbo', vmin=0, vmax=1, interpolation='nearest')
            if heights.any() and not (heights > 0).all():
                ax.contour((np.arange(heights.shape[0]) + .5) * 5,
                           (np.arange(heights.shape[1]) + .5) * 5, (heights.T > 0).astype(float),
                           levels=[.5], colors='#65717c', linewidths=.25, alpha=.6)
            ax.plot(motion[:, 0], motion[:, 1], color='#b5b9bf', linestyle='--', marker='.', markersize=2, linewidth=.9)
            center = _physical(formula.center(t))
            ax.scatter(*center[:2], marker='x', color='#fa3333', linewidths=2., s=65, zorder=8)
            if not (extent[0] <= center[0] <= extent[1] and extent[2] <= center[1] <= extent[3]):
                ax.text(.5, .025, f'Source outside map: ({center[0]:.1f}, {center[1]:.1f}) m',
                        transform=ax.transAxes, ha='center', va='bottom', color='#fa3333',
                        fontsize=7, bbox=dict(facecolor='white', edgecolor='none', alpha=.9))
            ax.set(xlim=extent[:2], ylim=extent[2:], xlabel='x (m)', ylabel='y (m)',
                   title=f'{case.capitalize()} | t={t:.0f} s')
            ax.tick_params(labelsize=7)
    fig.suptitle('Predetermined crossing stress case | one source, fixed straight line, 1 m/s | unchanged base city', fontsize=12)
    fig.subplots_adjust(left=.04, right=.93, bottom=.12, top=.89, wspace=.23, hspace=.3)
    fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap='turbo'),
                 cax=fig.add_axes([.948, .2, .01, .55]), label='Maximum normalized risk over height')
    fig.text(.5, .035, 'Red X: source center at panel time. Gray dotted/dashed line: predetermined 0-160 s motion. Fixed [0,1] colors; no frame renormalization.',
             ha='center', fontsize=9)
    fig.savefig(out / 'source_evolution.png', dpi=150)
    plt.close(fig)


def _route_diagnostics(out, environments, flights):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8))
    evidence = {}
    for column, case in enumerate(CASES):
        env = environments[case]
        formula = env['formula']
        reference = np.asarray(env['reference'], dtype=int)
        plans = flights[case, 'snapshot_once']['plans']
        initial = np.asarray(plans[0]['path'], dtype=int) if plans and plans[0]['success'] else None
        paths = [('Public pre-source reference', reference, '#526fa6')]
        if initial is not None:
            paths.append(('Initial adopted route', initial, '#d67c25'))
        times = np.arange(0., 161., 2.)
        data = {}
        for label, path, color in paths:
            snapshot_costs = np.array([_fees(formula.points(path[1:], t)).sum() for t in times])
            arrival_times = np.arange(1, len(path), dtype=float)
            arrival_risk = formula.points(path[1:], arrival_times)
            axes[0, column].plot(times, snapshot_costs, color=color, label=label + ' snapshot C(t)')
            axes[0, column].axhline(snapshot_costs[0], color=color, linestyle=':', linewidth=1., label=label + ' frozen C(0)')
            axes[1, column].plot(arrival_times, arrival_risk, color=color, label=label + ' I(v[k],k)')
            data[label] = dict(snapshot_times_s=times.tolist(), snapshot_costs=snapshot_costs.tolist(),
                               frozen_t0_cost=float(snapshot_costs[0]),
                               direct_departure_arrival_cost=float(_fees(arrival_risk).sum()),
                               departure_times_s=arrival_times.tolist(), departure_risks=arrival_risk.tolist())
        cross_time = env['source']['crossing_time_s']
        for ax in axes[:, column]:
            ax.axvline(cross_time, color='#c64b41', linestyle='--', linewidth=1., label='Predeclared crossing time')
            ax.grid(alpha=.18)
            ax.legend(fontsize=7)
        axes[0, column].set(title=f'{case.capitalize()} | fixed complete paths, changing snapshot',
                             xlabel='Snapshot time (s)', ylabel='Snapshot route cost')
        axes[1, column].set(title='Departure at t=0, evaluate each actual traversal time',
                             xlabel='Arrival step/time (s)', ylabel='Arrival risk I', ylim=(0, 1.05))
        for risk in (.2, .4, .6, .8):
            axes[1, column].axhline(risk, color='#9da6ad', linewidth=.6, alpha=.5)
        evidence[case] = data
    fig.suptitle('Route-cost diagnostics from saved paths only | no replanning or simulated flight rerun', fontsize=12)
    fig.tight_layout(rect=(0, .02, 1, .96))
    fig.savefig(out / 'route_change_diagnostics.png', dpi=150)
    plt.close(fig)
    return evidence


def _fmt(value, digits=3):
    return f'{value:.{digits}f}'


def _table(rows, case, prefix=''):
    lines = ['| 方法 | 成功 | N_search 含初次 | N_replan | N_expand | N_flight_steps | T / s | 完整C / 前缀 | 搜索 / s | 总规划 / s | 完整GIF | 末帧 |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |']
    for method in METHODS:
        row = rows[case, method]
        cost = _fmt(row['path_cost']) if row['success'] else f'—（前缀 {_fmt(row["path_cost"])}）'
        lines.append(f'| [{LABELS[method]}]({prefix}{method}.json) | {"到达" if row["success"] else "失败前缀"} | '
                     f'{int(row["search_calls"])} | {int(row["replanning_calls"])} | {int(row["expanded_nodes"])} | '
                     f'{int(row["flight_steps"])} | {_fmt(row["flight_seconds"], 0)} | {cost} | '
                     f'{_fmt(row["planner_runtime_s"])} | {_fmt(row["planning_pipeline_s"])} | '
                     f'[GIF]({prefix}{method}.gif) | [PNG]({prefix}{method}_final.png) |')
    return '\n'.join(lines)


def _comparison(rows, case, candidate):
    a, b = rows[case, candidate], rows[case, 'snapshot_once']
    if not a['success'] or not b['success']:
        return f'{LABELS[candidate]}与仅初次搜索至少一组失败，不比较失败前缀与完整费用。'
    delta = a['path_cost'] - b['path_cost']
    phrase = '相同' if math.isclose(delta, 0., abs_tol=1e-9) else ('下降' if delta < 0 else '上升') + f'{abs(delta) / b["path_cost"]:.2%}'
    return (f'{LABELS[candidate]}相对仅初次搜索：C {phrase}（{b["path_cost"]:.3f}→{a["path_cost"]:.3f}），'
            f'飞行步数 {int(b["flight_steps"])}→{int(a["flight_steps"])}，'
            f'搜索调用 {int(b["search_calls"])}→{int(a["search_calls"])}。')


def _event_vs_periodic(rows, case):
    event, periodic = rows[case, 'snapshot_event'], rows[case, 'snapshot_periodic']
    if not event['success'] or not periodic['success']:
        return '事件与周期至少一组失败，不将前缀与完整结果比较。'
    change = event['path_cost'] - periodic['path_cost']
    quality = 'C相同' if math.isclose(change, 0., abs_tol=1e-9) else ('C上升' if change > 0 else 'C下降') + f'{abs(change) / periodic["path_cost"]:.3%}'
    return (f'事件相对周期：搜索调用 {int(periodic["search_calls"])}→{int(event["search_calls"])}，'
            f'扩展数 {int(periodic["expanded_nodes"])}→{int(event["expanded_nodes"])}，{quality}；'
            f'实际飞行步数 {int(periodic["flight_steps"])}→{int(event["flight_steps"])}。')


def _coverage_table(environment):
    formula = environment['formula']
    lines = ['| 图层/时刻 | 投影 I≥0.2 | 投影 I≥0.8 | 投影饱和 I=1 |', '| --- | ---: | ---: | ---: |']
    for label, t, base_only in [('基础场t0', 0., True)] + [(f'新增总场t={t}s', float(t), False) for t in (0, 40, 80, 120, 160)]:
        projection = formula.field(t, base_only=base_only).max(axis=2)
        fractions = [float(np.mean(projection >= threshold)) for threshold in (.2, .8, 1.)]
        lines.append('| ' + label + ' | ' + ' | '.join(f'{100 * f:.3f}%' for f in fractions) + ' |')
    return '\n'.join(lines)


def _event_table(flight):
    lines = ['| 触发时刻 / s | 余程费用变化 | 费用阈值 | 升档点数 / 阈值 | 触发原因 |',
             '| ---: | ---: | ---: | --- | --- |']
    for event in flight['check_events']:
        if event['should_replan']:
            lines.append(f'| {event["time_s"]:.0f} | {event["cost_change"]:.3f} | {event["cost_threshold"]:.3f} | '
                         f'{event["worsened_bin_points"]} / {event["bin_threshold"]} | {event["reason"]} |')
    return '\n'.join(lines)


def _case_report(out, case, rows, flights, environment):
    folder = out / case
    source = environment['source']
    original = environment['original_reference']
    lines = [f'# {CASE_LABELS[case]}：固定直线移动源与重规划', '',
             '[返回总报告](../README.md) · [源变化图](../source_evolution.png) · '
             '[固定路线费用诊断](../route_change_diagnostics.png) · [全部轨迹](methods_paths.png) · [飞行遥测](methods_telemetry.png)', '',
             _table(rows, case), '', _comparison(rows, case, 'snapshot_periodic'), '',
             _comparison(rows, case, 'snapshot_event'), '', _event_vs_periodic(rows, case), '',
             _event_table(flights[case, 'snapshot_event']), '',
             f'公共源构造参考来自加源前的 strong_event：搜索扩展数 {original["expanded_nodes"]}，'
             f'实际飞行 {original["steps"]} 步。二者是不同指标，旧记录中的“strong 151”若指 expanded_nodes，就是扩展151个节点，'
             '不能当作额外飞行次数；各组本轮实际飞行步数见 N_flight_steps。', '',
             f'源初始中心 c0=`{source["center0"]}`，速度（格/s）=`{source["velocity_voxels_s"]}`；'
             f'预登记穿越时刻 {source["crossing_time_s"]:.0f}s，穿越点=`{source["crossing_point"]}`。'
             '速度恒为1m/s，σ=25m，归一化孤立峰值1.1，固定高度，不随UAV改变，不反弹或启动。', '',
             f'基础场t0与来源保存图最大误差 {environment["base_t0_max_error"]:.3g}，新增总场t0最大变化 '
             f'{environment["total_t0_max_change"]:.6f}；只声称基础场保持，不声称新增总场t0等价作者原图。', '',
             _coverage_table(environment), '',
             '覆盖为整张图沿高度取最大风险后的面积比例，包含建筑列；饱和为固定基础尺度归一化后clip到1。', '',
             '源按加源前公共参考路径的中点及前后8步切向之法向构造，用于可重复交叉压力测试。'
             '它不是自然随机移动源的出现概率，更不是实时追随本轮UAV。风险上升是软代价恶化，原路线可能仍完全几何可行。', '',
             'N_search 包含初次及所有成功/失败搜索；N_replan=max(0,N_search−1)；N_expand 累计节点扩展（含重开）；'
             'N_flight_steps 为实际六邻接动作数，T=N_flight_steps秒，L=5×步数米。计算时仿真暂停，因此T不含规划墙钟。', '',
             '回放红X为当前新增源中心，灰点虚线为预登记直线路径；楼体/相机/固定高度风险切片全帧固定。'
             'GIF末帧停留后从同一航次t0循环，不是下一段飞行。全部帧独立解码与静态几何SHA见核验记录。', '',
             '[独立全部核验](../verify.json) · [场景](scene.npz) · [基础参数与新增源](risk_model.json) · '
             '[场景身份](scene_identity.json) · [公共参考路线](reference_path.json) · [渲染核验](render_verification.json)']
    failures = [f'`{method}`：{flights[case, method].get("failure_reason")}' for method in METHODS if not rows[case, method]['success']]
    if failures:
        lines += ['', '失败保留：' + '；'.join(failures) + '。']
    (folder / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def report(run_id):
    """Audit/report ROOT/outputs/run_id after numerical AND rendering completion."""
    if not run_id or Path(run_id).name != run_id:
        raise ValueError('run_id must be a single output directory name')
    out = ROOT / 'outputs' / run_id
    completion, render_completion, registration, rows, flights = _load_completed(out)
    checks, environments = _audit(out, registration, rows, flights)
    failed = [check for check in checks if not check['passed']]
    verification = dict(schema='uav.moving_source.independent_audit.v1', utc=utc(),
                        groups=6, all_checks_passed=not failed, checks=checks,
                        independent_formula=True, no_planning_or_flight_execution=True,
                        checks_failed=len(failed), checks_total=len(checks))
    atomic(out / 'verify.json', verification)
    if failed:
        raise AssertionError(f'Independent moving-source audit failed: {[c["name"] for c in failed]}')
    _source_evolution(out, environments)
    diagnostics = _route_diagnostics(out, environments, flights)
    verification['route_diagnostics'] = diagnostics
    atomic(out / 'verify.json', verification)
    for case in CASES:
        _case_report(out, case, rows, flights, environments[case])
    successes = sum(row['success'] for row in rows.values())
    contract = os.path.relpath(ROOT / 'docs/city_moving_source_trial.md', out).replace(os.sep, '/')
    lines = ['# 一个固定移动源：同核 A* 的不重规划、周期与事件对照', '',
             f'两固定案例×三种策略，{successes}/6组到达。全部采用同一强下界A*搜索核、同一建筑/起终点/动态场；'
             '本轮无LLM调用、无训练、无GPU，不宣称LLM效果。', '',
             '[案例一全部GIF](development/README.md) · [案例二全部GIF](validation/README.md) · [机器指标](metrics.csv) · [独立核验](verify.json)', '',
             '![新增源沿预登记直线运动](source_evolution.png)', '',
             '这是预登记的路线交叉压力案例：用加源前公共strong_event完整参考路径的中点、前后8步切向及水平法向，'
             '一次性确定新增源起点和速度。它不是自然随机移动源样本，也不根据本轮UAV动作定位或追随。'
             'σ=5格=25m、速度0.2格/s=1m/s、孤立归一化峰值1.1；原基础高斯分量/调度/归一化尺度、建筑及端点保持。'
             '新增源在t0已存在，因此新增总图t0已改变，不能声称总图等价作者静态原图。', '',
             '红X为各面板时刻源中心，灰点虚线为同一条预登记运动线。全部图同色标0–1，固定基础归一化，不逐帧归一化。'
             '这些是无量纲合成规划风险，不是已验证的真实辐射传播模型。', '']
    for case in CASES:
        lines += [f'**{CASE_LABELS[case]}**', '', _table(rows, case, prefix=case + '/'), '',
                  _comparison(rows, case, 'snapshot_periodic'), '', _comparison(rows, case, 'snapshot_event'), '',
                  _event_vs_periodic(rows, case), '']
    lines += ['![同一保存路线在不同时刻的费用和实际穿越风险](route_change_diagnostics.png)', '',
              '上排在每个快照时刻，把同一条完整公共参考路线与本轮初次采纳路线全部重新估价；水平点线是各自t0冻结费用，'
              '不是飞行中的累计C，也不是已飞前缀费用。下排分别假定t0出发，按保存路径第k个点的真实预计到达时刻k计算I(vₖ,k)。'
              '公共参考路线用于场构造；初次采纳路线才是不重规划组实际执行路线。图来自已保存路径的公式查询，没有重新搜索或重飞。', '',
              '风险上升不把道路变成新障碍：建筑始终静态，原路线通常仍几何可行，只是软进入代价变差。'
              '三组共享全局动态公式，但搜索均只用当前快照；不是精确时序最优搜索。'
              '事件每5步检查相同余程点相对采纳时冻结快照的费用恶化≥max(4,5%冻结余程费用)，'
              '或风险升档点≥max(3,ceil(8%余程点数))，正常最小间隔15s；周期组每10步搜索。', '',
              'N_search为所有搜索调用，含初次；N_replan为其减一；N_expand为节点扩展，和UAV飞行步数不同。'
              '旧强A*的151若来自expanded_nodes，含义是节点扩展151，不是重规划151次；飞行151步须看steps/flight_steps。'
              '本轮分别列出这些量，初次与失败搜索没有隐藏。', '',
              'C按实际到达点与时刻求Σ[1+exp(q(I))]，起点不收费；q五档−0.5/0/0.5/1/1.5，分界0.2/0.4/0.6/0.8。'
              'T为真实仿真动作时间，等于飞行步数秒，L=5×步数米；模拟在计算期间暂停，搜索墙钟另报。'
              '失败只报执行前缀，不能用较低前缀C或较早停止声称优于完整到达。', '',
              '独立核验从来源文件与保存参数重新求基础场和新增线性源，核查原占据/端点/基础模型/尺度、基础t0和总t0差异、'
              '公共参考中点法向构造、多个时刻中心/点查询/全图查询、实际arrival费用、完整路径和采用前缀、'
              '每次规划冻结SHA/冻结风险、事件阈值及搜索/扩展/飞行计数。全部GIF逐帧解码，逐帧静态mesh/占据/相机SHA一致；结果见verify.json。', '',
              '两案例已在开发中查看，只能用于机制与趋势核查，不是统计泛化证明；保留无收益与负结果。'
              '飞前LLM构建算子策略、飞中一次更新属于后续独立方法层，未在本轮执行。', '',
              f'[冻结合同]({contract}) · [运行登记](registration.json) · [数值完成](numerical_completed.json) · '
              '[渲染完成](render_completed.json) · [冻结执行源码](frozen_source/)', '',
              f'数值完成时间：{completion.get("utc")}；数值墙钟 {completion["wall_s"]:.3f}s；'
              f'出图墙钟 {render_completion["wall_s"]:.3f}s。']
    (out / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return dict(groups=6, successes=successes, checks=len(checks),
                report=str(out / 'README.md'), independent_audit=str(out / 'verify.json'))
