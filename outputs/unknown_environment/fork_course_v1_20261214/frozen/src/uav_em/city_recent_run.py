"""Recent-map experiment on the existing frozen cities, with external actor receipts."""
from pathlib import Path
import csv
import json
import math
import shutil
import time

import numpy as np

from .io import ROOT, atomic, digest, read, utc, write
from .city_moving_run import load
from .city_search_methods import search, validate_path
from .city_replan_trigger import evaluate_route_change, risk_levels
from .city_recent_maps import (compile_policy, fees, predict, public_packet,
                               rule_policy, time_search)


CASES = ('development', 'validation')
METHODS = ('snapshot_periodic', 'snapshot_event', 'rule_operators', 'llm_operators')
SOURCE = ROOT / 'outputs/known_city/city_moving_source_v1_20261210'
LABELS = dict(snapshot_periodic='A* / periodic 10s', snapshot_event='A* / event',
              rule_operators='Observed maps / rule operators', llm_operators='Observed maps / LLM operators')


def location(run_id):
    if not run_id or Path(run_id).name != run_id:
        raise ValueError('one new run directory name required')
    return ROOT / 'outputs/known_city' / run_id


def prepare(run_id):
    out = location(run_id)
    out.mkdir(exist_ok=False)
    frozen = {}
    names = ['run.py', 'src/uav_em/cli.py', 'src/uav_em/city_recent_maps.py',
             'src/uav_em/city_recent_run.py', 'src/uav_em/city_recent_audit.py', 'src/uav_em/city_search_methods.py',
             'src/uav_em/city_replan_trigger.py', 'src/uav_em/city_comparison_replay.py',
             'docs/tracks/known_city/recent_maps_contract.md', 'tests/test_city_recent_maps.py']
    for name in names:
        target = out / 'frozen_source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
        frozen[name] = digest(target.read_bytes())
    registration = dict(schema='uav.recent_maps.experiment.v1', created_utc=utc(),
                        cases=CASES, methods=METHODS, source=str(SOURCE.relative_to(ROOT)),
                        frame_times_preflight=[-15, -10, -5, 0], publication_interval_s=5,
                        frame_history=4, map_latency_s=0, map_noise=False, forecast_horizon_s=15,
                        preflight_history='synthetic backward evaluation of the same frozen formulas',
                        first_round_model_calls=1, in_flight_revision=False,
                        per_flight_wall_s=60, per_search_wall_s=30, max_search_expansions=50000,
                        max_flight_steps=400, simulation_paused_during_planning=True,
                        timing='non-overlapping measured pipeline segments + external request envelope',
                        model_cost=None, tokens=None, training=False, source_hashes={}, frozen_sha256=frozen)
    write(out / 'registration.json', registration)
    for case in CASES:
        folder = out / case
        folder.mkdir()
        for name in ('scene.npz', 'risk_model.json'):
            shutil.copyfile(SOURCE / case / name, folder / name)
            registration['source_hashes'][case + '/' + name] = digest((folder / name).read_bytes())
        began = time.monotonic()
        world = load(folder)
        with np.load(folder / 'scene.npz') as data:
            occupancy = data['occupancy'].astype(bool)
            start, goal = tuple(map(int, data['start'])), tuple(map(int, data['goal']))
        times = [-15, -10, -5, 0]
        frames = np.asarray([world.field(t) for t in times])
        reference = search(occupancy, fees(frames[-1]), start, goal,
                           deadline=time.monotonic() + 30, max_expansions=50000)
        reference = {k: None if isinstance(v, float) and not math.isfinite(v) else v
                     for k, v in reference.items()}
        if not reference['success']:
            write(folder / 'prepare_failure.json', reference)
            raise RuntimeError('common reference search failed: ' + case)
        packet, packet_s = public_packet(occupancy, times, frames, start, goal, reference['path'])
        initialization_s = time.monotonic() - began
        np.savez_compressed(folder / 'preflight_frames.npz', times=times, fields=frames)
        write(folder / 'reference.json', reference)
        write(folder / 'public_packet.json', packet)
        write(folder / 'preflight.json', dict(initialization_s=initialization_s, packet_s=packet_s,
                                            reference_search_s=reference['runtime'],
                                            packet_sha256=digest(packet), synthetic_history=True))
        write(folder / 'rule_policy.json', rule_policy(packet))
    atomic(out / 'registration.json', registration)
    return out


def model_request(run_id, case):
    folder = location(run_id) / case
    packet = read(folder / 'public_packet.json')
    write(folder / 'actor_request.json', dict(started_utc=utc(), started_monotonic=time.monotonic(),
          packet_sha256=digest(packet), fork_turns='none', tools_allowed=False,
          isolation='fresh scientific actor context; tools prohibited by instruction, not a separate sandbox',
          requested_model=None, exact_model=None, tokens=None, cost=None))
    return folder / 'public_packet.json'


def accept_response(run_id, case):
    folder = location(run_id) / case
    received = time.monotonic()
    request = read(folder / 'actor_request.json')
    raw = (folder / 'actor_raw.txt').read_text()
    receipt = dict(received_utc=utc(), elapsed_s=received - request['started_monotonic'],
                   request_sha256=digest(request), raw_sha256=digest(raw.encode()),
                   success=False, error=None, policy=None,
                   elapsed_kind='observed orchestration request-to-receipt envelope; not model-only inference',
                   exact_model=None, tokens=None, cost=None)
    try:
        def unique(pairs):
            value = {}
            for key, item in pairs:
                if key in value:
                    raise ValueError('duplicate response key')
                value[key] = item
            return value
        value = json.loads(raw, object_pairs_hook=unique,
                           parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)))
        if set(value) != {'trend', 'route_hypothesis', 'policy'}:
            raise ValueError('response must contain trend, route_hypothesis, policy')
        if not isinstance(value['trend'], list) or not 1 <= len(value['trend']) <= 6:
            raise ValueError('one to six public trend statements required')
        if not all(isinstance(s, str) and 0 < len(s) <= 1500 for s in value['trend']):
            raise ValueError('invalid trend statements')
        if not isinstance(value['route_hypothesis'], str) or not 0 < len(value['route_hypothesis']) <= 3000:
            raise ValueError('invalid route hypothesis')
        receipt.update(success=True, policy=compile_policy(value['policy']), evidence=value)
    except (ValueError, TypeError) as exc:
        receipt['error'] = str(exc)
    receipt['parse_validation_s'] = time.monotonic() - received
    write(folder / 'actor_receipt.json', receipt)
    return receipt


def improve(occupancy, prediction, current_path, step, policy, deadline):
    """Every decision here depends only on the passed observations/prediction."""
    began = time.monotonic()
    original = [tuple(v) for v in current_path]
    start, goal = original[0], original[-1]
    validate_path(occupancy, fees(prediction.latest), original, start, goal)
    original_cost = prediction.route_cost(original, step)
    best, best_cost, chosen = original, original_cost, None
    attempts = []
    window = policy['window_steps']
    candidates = []
    for i in range(len(original) - window):
        a, b = original[i], original[i + window]
        if sum(abs(x - y) for x, y in zip(a, b)) != window:
            continue
        leg = original[i:i + window + 1]
        upper = prediction.route_cost(leg, step + i) - window * float(fees(0.))
        if upper >= 1.:
            candidates.append((-upper, i))
    candidates.sort()
    for action in policy['order'][1:]:
        if len(attempts) >= policy['max_searches_per_event'] or time.monotonic() >= deadline:
            break
        if action == 'EQUAL_TIME':
            # One top window per action preserves one search for the global operation.
            if not candidates:
                continue
            upper, offset = candidates[0]
            leg = original[offset:offset + window + 1]
            result = time_search(occupancy, prediction, leg[0], leg[-1], step + offset,
                                 equal_steps=window, max_steps=window, deadline=min(deadline, time.monotonic() + 30))
            candidate = original[:offset] + (result['path'] or []) + original[offset + window + 1:]
            result.update(window_offset=offset, improvement_upper_bound=-upper)
        else:
            result = time_search(occupancy, prediction, start, goal, step,
                                 max_steps=400 - step, deadline=min(deadline, time.monotonic() + 30))
            candidate = result['path']
        result.update(action=action, accepted=False)
        attempts.append(result)
        if not result['success']:
            continue
        candidate, _ = validate_path(occupancy, fees(prediction.latest), candidate, start, goal)
        if tuple(goal) in candidate[:-1]:
            result.update(success=False, failure_reason='goal_reached_before_equal_time_segment_ended')
            continue
        if step + len(candidate) - 1 > 400:
            result.update(success=False, failure_reason='remaining_flight_budget')
            continue
        fee = prediction.route_cost(candidate, step)
        result['complete_predicted_cost'] = fee
        if time.monotonic() >= deadline:
            result.update(success=False, failure_reason='deadline_after_validation')
        elif fee < best_cost and original_cost - fee >= 1.:
            best, best_cost = candidate, fee
            chosen = len(attempts) - 1
    adopted = best != original
    for index, record in enumerate(attempts):
        record['accepted'] = bool(adopted and index == chosen)
    return dict(path=best, original_predicted_cost=original_cost, predicted_cost=best_cost,
                adopted=adopted, attempts=attempts, wall_s=time.monotonic() - began,
                status='ADOPT' if adopted else 'KEEP', prediction=prediction.metadata())


def execute(occupancy, start, goal, world, method, frames, times, reference, preflight,
            policy=None, actor_receipt=None):
    began = time.monotonic()
    model_s = float(actor_receipt['elapsed_s']) if actor_receipt else 0.
    parse_s = float(actor_receipt.get('parse_validation_s', 0.)) if actor_receipt else 0.
    available = 60. - model_s - parse_s - preflight['initialization_s']
    deadline = began + max(0., available)
    position = tuple(start)
    route = [tuple(p) for p in reference['path']]
    frames, times = list(frames), list(times)
    started = time.monotonic()
    prediction = predict(times, frames, 0)
    initial_prediction_s = time.monotonic() - started
    plans = [dict(step=0, time_s=0., success=True, path=route, adopted=True,
                  expanded_nodes=reference['expanded_nodes'], runtime=reference['runtime'],
                  source='shared preflight snapshot search', prediction=prediction.metadata())]
    attempts = [dict(step=0, action='INITIAL_SNAPSHOT', **reference)]
    checks, publications, prediction_errors = [], [], []
    adopted_risk = np.asarray(frames[-1])[tuple(np.asarray(route[1:]).T)].tolist()
    trajectory = [dict(step=0, time_s=0., voxel=list(position), risk=float(world.points(np.asarray([position]), 0)[0]),
                       transition_cost=0., cumulative_cost=0.)]
    step, total, last_event = 0, 0., 0
    forecast_s = monitor_s = pipeline_s = 0.
    map_s = 0.
    failure = None
    if actor_receipt and not actor_receipt['success']:
        failure = 'invalid_actor_response:' + str(actor_receipt['error'])
    if available <= 0:
        failure = 'model_or_preflight_exceeded_group_wall_budget'
    while position != tuple(goal) and step < 400 and not failure:
        if time.monotonic() >= deadline:
            failure = 'group_wall_budget'
            break
        try:
            if len(route) < 2:
                raise ValueError('adopted_route_exhausted')
            nxt = tuple(route[1])
            if occupancy[nxt] or sum(abs(x - y) for x, y in zip(nxt, position)) != 1:
                raise ValueError('illegal_move')
            position, step = nxt, step + 1
            risk = float(world.points(np.asarray([position]), step)[0])
            fee = float(fees(risk))
            total += fee
            trajectory.append(dict(step=step, time_s=float(step), voxel=list(position), risk=risk,
                                   transition_cost=fee, cumulative_cost=total))
            route, adopted_risk = route[1:], adopted_risk[1:]
            if position == tuple(goal):
                break
            if step % 5:
                continue
            event_began = time.monotonic()
            started = time.monotonic()
            current = world.field(step)  # Only the newly published frame enters the planner.
            map_s += time.monotonic() - started
            suffix = np.asarray(route[1:], dtype=int).reshape(-1, 3)
            old_risk = prediction.points(suffix[:15], step)
            observed = current[tuple(suffix[:15].T)]
            mismatch = int(np.count_nonzero(risk_levels(old_risk) != risk_levels(observed)))
            prediction_errors.append(dict(step=step, old_issued_s=prediction.issued_s,
                                           compared_points=suffix[:15].tolist(), bin_mismatches=mismatch))
            frames, times = (frames + [current])[-4:], (times + [step])[-4:]
            publications.append(dict(sample_time_s=step, received_time_s=step,
                                     sha256=digest(current.tobytes())))
            started = time.monotonic()
            prediction = predict(times, frames, step)
            forecast_s += time.monotonic() - started
            started = time.monotonic()
            event = evaluate_route_change(current[tuple(suffix.T)], adopted_risk, step - last_event)
            event.update(step=step, prediction=prediction.metadata(), mismatch_points=mismatch)
            if method == 'snapshot_periodic':
                should_search = step - last_event >= 10
            elif method == 'snapshot_event':
                should_search = event['should_replan']
            else:
                upcoming = prediction.points(suffix[:15], step + np.arange(1, len(suffix[:15]) + 1))
                arrival = policy['trigger'] == 'route_change_or_arrival' and np.count_nonzero(upcoming >= .6) >= 3
                should_search = (event['trigger_candidate'] or arrival) and step - last_event >= policy['cooldown_s']
                event.update(arrival_candidate=bool(arrival), selected_cooldown_s=policy['cooldown_s'])
            event['should_search'] = bool(should_search)
            monitor_s += time.monotonic() - started
            if should_search:
                last_event = step
                if method in ('snapshot_periodic', 'snapshot_event'):
                    result = search(occupancy, fees(current), position, goal,
                                    deadline=min(deadline, time.monotonic() + 30), max_expansions=50000)
                    result = {k: None if isinstance(v, float) and not math.isfinite(v) else v
                              for k, v in result.items()}
                    attempts.append(dict(step=step, action='SNAPSHOT_ASTAR', **result))
                    if not result['success']:
                        failure = 'search:' + result['failure_reason']
                    else:
                        route, _ = validate_path(occupancy, fees(current), result['path'], position, goal)
                        plans.append(dict(step=step, time_s=float(step), **result, adopted=True,
                                          predicted_cost=prediction.route_cost(route, step), prediction=prediction.metadata()))
                        adopted_risk = current[tuple(np.asarray(route[1:]).T)].tolist()
                else:
                    result = improve(occupancy, prediction, route, step, policy, deadline)
                    event['operator_result'] = result
                    attempts.extend(dict(step=step, **record) for record in result['attempts'])
                    if result['adopted']:
                        route = result['path']
                        adopted_risk = current[tuple(np.asarray(route[1:]).T)].tolist()
                        plans.append(dict(step=step, time_s=float(step), success=True, path=route, adopted=True,
                                          prediction=prediction.metadata(), predicted_cost=result['predicted_cost']))
            event['pipeline_s'] = time.monotonic() - event_began
            pipeline_s += event['pipeline_s']
            checks.append(event)
        except Exception as exc:
            failure = 'execution_exception:' + repr(exc)
    success = position == tuple(goal)
    planner_s = preflight['initialization_s'] + initial_prediction_s + parse_s + pipeline_s
    return dict(method=method, label=LABELS[method], success=success,
                failure_reason=None if success else failure or 'maximum_flight_steps',
                trajectory=trajectory, plans=plans, check_events=checks, searches=attempts,
                publications=publications, forecast_errors=prediction_errors,
                policy=policy, actor_receipt=actor_receipt, llm_calls=int(actor_receipt is not None),
                steps=step, flight_steps=step, flight_seconds=float(step), distance_m=step * 5.,
                path_cost=total, cost_scope='complete' if success else 'failure_prefix',
                planning_calls=len(attempts), search_calls=len(attempts), replanning_calls=max(0, len(attempts) - 1),
                expanded_nodes=sum(r['expanded_nodes'] for r in attempts),
                planner_runtime_s=sum(r['runtime'] for r in attempts),
                planning_pipeline_s=planner_s + model_s, nonmodel_pipeline_s=planner_s,
                request_envelope_s=model_s, forecast_s=forecast_s, monitor_s=monitor_s,
                initial_prediction_s=initial_prediction_s, parse_validation_s=parse_s,
                publisher_s=map_s, preflight_s=preflight['initialization_s'],
                execution_wall_s=time.monotonic() - began,
                trigger_policy=dict(label='latest observed maps, causal prediction, one preflight model request' if actor_receipt
                                    else 'latest observed maps, causal prediction; model calls 0'),
                information_mode='recent_four_published_frames; future unknown',
                simulation_clock='paused during all computation')


def execute_saved(run_id, *, numeric_only=False):
    out = location(run_id)
    registration = read(out / 'registration.json')
    for name, expected in registration['frozen_sha256'].items():
        if digest((ROOT / name).read_bytes()) != expected:
            raise ValueError('registered implementation changed: ' + name)
    for name, expected in registration['source_hashes'].items():
        if digest((out / name).read_bytes()) != expected:
            raise ValueError('registered environment input changed: ' + name)
    for case in CASES:
        folder = out / case
        world = load(folder)
        with np.load(folder / 'scene.npz') as data:
            occupancy = data['occupancy'].astype(bool)
            start, goal = tuple(map(int, data['start'])), tuple(map(int, data['goal']))
        with np.load(folder / 'preflight_frames.npz') as data:
            frames, times = data['fields'], data['times'].tolist()
        for method in METHODS:
            if numeric_only and method == 'llm_operators':
                continue
            target = folder / (method + '.json')
            if target.exists():
                continue
            receipt = read(folder / 'actor_receipt.json') if method == 'llm_operators' else None
            policy = receipt['policy'] if receipt else read(folder / 'rule_policy.json')
            result = execute(occupancy, start, goal, world, method, frames, times,
                             read(folder / 'reference.json'), read(folder / 'preflight.json'), policy, receipt)
            write(target, result)
            print(case, method, result['success'], 'T', result['steps'], 'C', round(result['path_cost'], 6),
                  'searches', result['search_calls'], 'expansions', result['expanded_nodes'],
                  'pipeline_s', round(result['planning_pipeline_s'], 4), flush=True)
    return out


def report(run_id):
    out = location(run_id)
    rows, verifications = [], []
    for case in CASES:
        folder = out / case
        world = load(folder)
        with np.load(folder / 'scene.npz') as data:
            occupancy = data['occupancy'].astype(bool)
            start, goal = tuple(data['start']), tuple(data['goal'])
        for method in METHODS:
            f = read(folder / (method + '.json'))
            path = [r['voxel'] for r in f['trajectory']]
            validate_path(occupancy, np.ones(occupancy.shape), path, start, path[-1])
            actual = fees(world.points(np.asarray(path[1:], dtype=int).reshape(-1, 3), np.arange(1, len(path))))
            if not np.allclose(actual, [r['transition_cost'] for r in f['trajectory'][1:]], rtol=0, atol=1e-9):
                raise AssertionError('actual entering fee mismatch')
            if abs(float(actual.sum()) - f['path_cost']) > 1e-6 or f['success'] != (tuple(path[-1]) == goal):
                raise AssertionError('arrival or full cost mismatch')
            for event in f['check_events']:
                if max(event['prediction']['frame_times']) > event['step']:
                    raise AssertionError('unpublished frame used')
            verifications.append(dict(case=case, method=method, geometry_and_fees=True,
                                      published_times_valid=True, trajectory_points=len(path)))
            fields = ('success', 'failure_reason', 'flight_seconds', 'path_cost', 'cost_scope',
                      'search_calls', 'expanded_nodes', 'nonmodel_pipeline_s', 'request_envelope_s',
                      'planning_pipeline_s', 'llm_calls')
            rows.append(dict(case=case, method=method, **{k: f[k] for k in fields}))
    with (out / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# 近期四帧地图与一次 LLM 调用的配对实验', '',
             '两固定场，飞前合成历史 −15/−10/−5/0 s，飞中每 5 s 发布。首轮地图全覆盖、零延迟；未来仅由因果外推估计。', '',
             '| 案例 | 方法 | 到达 | T/s | 完整C或失败前缀 | 搜索/扩展 | 数值流水线/s | 请求包络/s | 合计/s | 回放 |',
             '|---|---|---|---:|---:|---|---:|---:|---:|---|']
    for r in rows:
        link = r['case'] + '/' + r['method'] + '.gif'
        lines.append(f"| {r['case']} | {r['method']} | {r['success']} | {r['flight_seconds']:.0f} | "
                     f"{r['path_cost']:.6f} ({r['cost_scope']}) | {r['search_calls']}/{r['expanded_nodes']} | "
                     f"{r['nonmodel_pipeline_s']:.4f} | {r['request_envelope_s']:.4f} | {r['planning_pipeline_s']:.4f} | [GIF]({link}) |")
    lines += ['', '飞行时间按仿真动作计，计算时暂停。请求包络含编排和响应收取，精确模型推理、token及费用未知。各组复用同一飞前快照参考搜索，并各自计入其测得初始化开销。合计为无重叠规划片段加请求包络，渲染另计。', '',
              'LLM 看同一份粗网格多帧与公共参考路线样本，输出趋势、航路假设及受限策略。数值核共享四帧线性外推预测，飞前一次调用，飞中无模型修订。趋势原答见各案例 actor_raw.txt，不能以策略合法或飞行到达证明趋势正确。', '',
              '[指标](metrics.csv) · [登记](registration.json) · [逐步核查](verification.json)']
    (out / 'README.md').write_text('\n'.join(lines) + '\n')
    atomic(out / 'verification.json', dict(utc=utc(), flights=verifications, future_truth_used_by_planner=False,
                                          unknown_scientific_model_details=None))
    return out


def render(run_id):
    from .city_comparison_replay import render_case
    out = location(run_id)
    began = time.monotonic()
    for case in CASES:
        folder = out / case
        render_case(folder, load(folder), {m: read(folder / (m + '.json')) for m in METHODS})
    atomic(out / 'render_completed.json', dict(utc=utc(), wall_s=time.monotonic() - began, flights=8))
    return out
