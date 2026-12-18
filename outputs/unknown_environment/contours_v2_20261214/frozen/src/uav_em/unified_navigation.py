"""Optional initial spectrum, persistent point memory, warning-guided branches."""
from copy import deepcopy
from pathlib import Path
import json
import math
import shutil
import time

import numpy as np

from .io import ROOT, atomic, digest, read, utc, write
from .mission import geometry, menu_routes, NOMINAL, settings
from .cooperative import GridConnector, Trajectory, joined
from .corridor_protocol import parse_proposal
from .path_metrics import path_length
from .prior_memory_gp import PriorMemoryGP, SpectrumPrior


def folder_for(run_id):
    if not run_id or Path(run_id).name != run_id:
        raise ValueError('one fresh directory name required')
    return ROOT / 'outputs/unknown_environment' / run_id


def initial_plan(prior, connector):
    if prior is None:
        route = joined(connector, [NOMINAL[0]], NOMINAL[1:])
        if route is None or path_length(route) > 125.:
            raise ValueError('no complete initial geometry route')
        row = dict(route=route, snapshot_cost=None, length_m=path_length(route),
                   snapshot_peak_margin_db=None, information='geometry only, spectrum unknown')
        return row, [row]
    candidates = []
    for route in menu_routes([10., 50.], NOMINAL):
        route = joined(connector, [route[0]], route[1:])
        if route is None or path_length(route) > 125.:
            continue
        motion = Trajectory(route, 5., 3., 0.)
        xy, clocks, ds = motion.quadrature(motion.duration)
        values = prior.mean(xy)
        candidates.append(dict(route=route, snapshot_cost=path_length(route) + float(ds @ 10 ** ((values + 80.) / 10.)),
                               length_m=path_length(route), snapshot_peak_margin_db=float(values.max() + 70.)))
    if not candidates:
        raise ValueError('no legal initial route')
    return min(candidates, key=lambda r: r['snapshot_cost']), candidates


def prepare(run_id, *, initial_spectrum='known'):
    from .radio_world import RadioWorld
    out = folder_for(run_id)
    out.mkdir(exist_ok=False)
    original = ROOT / 'outputs/unknown_environment/private_scenario.json'
    shutil.copyfile(original, out / 'private_scenario.json')
    world = RadioWorld(read(out / 'private_scenario.json'))
    points = np.array([[x, y] for y in range(0, 101, 4) for x in range(0, 121, 4)])
    if initial_spectrum not in ('known', 'none'):
        raise ValueError('initial spectrum mode must be known or none')
    values = world.truth(points, 0.).reshape(26, 31) if initial_spectrum == 'known' else None
    if values is not None:
        np.save(out / 'initial_spectrum.npy', values)
    best, candidates = initial_plan(SpectrumPrior(values) if values is not None else None, GridConnector())
    write(out / 'initial_plan.json', dict(selected=best, candidates=candidates, information_time_s=0.,
                                         selection='geometric menu, initial snapshot only'))
    names = ['run.py', 'AGENTS.md', 'src/uav_em/unified_navigation.py', 'src/uav_em/prior_memory_gp.py',
             'src/uav_em/onboard_run.py', 'src/uav_em/cooperative_branch.py',
             'src/uav_em/branch_operator.py', 'src/uav_em/onboard.py', 'src/uav_em/warning.py',
             'src/uav_em/cooperative.py', 'src/uav_em/onboard_replay.py', 'src/uav_em/point_gp.py',
             'src/uav_em/outcome.py', 'src/uav_em/link.py', 'src/uav_em/cli.py',
             'tests/test_prior_memory_gp.py', 'docs/unified_navigation_method.md']
    hashes = {}
    for name in names:
        target = out / 'frozen_source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
        hashes[name] = digest(target.read_bytes())
    write(out / 'registration.json', dict(schema='uav.unified_navigation.v1', created_utc=utc(),
          prior='exact synthetic t0 received-power snapshot, bilinear 4m grid' if values is not None else 'absent',
          prior_time_s=0., online_input='own-position noisy 1Hz points only',
          source_sha256=digest(original.read_bytes()), prior_sha256=digest(values.tobytes()) if values is not None else None,
          source_reused=True, dimensions='2D fixed-altitude planning with original building clearance',
          simulation_pauses_for_compute=True, wall_s=1200, rrt_samples_per_event=96,
          max_events=12, max_llm_calls=2, per_request_timeout_s=240,
          frozen_sha256=hashes, experiments=['one prior-assisted onboard flight'],
          model=None, model_tokens=None, model_cost=None, training=False))
    (out / 'requests').mkdir()
    return out


class ScientificProposer:
    def __init__(self, out):
        self.out = out
        self.calls = 0

    def __call__(self, price, prepared, incumbent, observations, notifications):
        self.calls += 1
        folder = self.out / 'requests' / f'D{self.calls:03d}'
        folder.mkdir()
        model = price.model.model
        offered = []
        for group in prepared['groups']:
            nodes = [n for n in prepared['nodes'] if n['group_id'] == group['id']]
            offered.extend(sorted(nodes, key=lambda n: (n['seed_J'], n['id']))[:3])
        nodes = []
        for n in offered:
            p = np.asarray([n['xy']] * 3)
            m, s, c = model.predict(p, price.now + np.array([0., 3., 6.]))
            nodes.append(dict(id=n['id'], xy=n['xy'], group=n['group_id'],
                              forecast_dbm=np.round(m, 2).tolist(), std_db=np.round(s, 2).tolist(),
                              prior_dbm=round(float(model.prior_mean(p[:1])[0]), 2),
                              complete_length_m=round(path_length(n['seed_xy']), 2)))
        memories = model.memory_snapshot()
        packet = dict(schema='uav.unified_branch.public.v1', observed_until_s=model.now,
                      branch_root_time_s=price.now, root_xy=price.position, goal=[110., 50.],
                      bounds=[120., 100.], buildings=[[17, 44, 25, 56], [47, 41, 63, 59]],
                      input=('initial map prior remains active' if model.prior is not None else 'initial spectrum absent')
                            + '; only own-point updates; no future truth',
                      forecast_offsets_s=[0, 3, 6], forecast='conditional residual GP; uncertainty uncalibrated',
                      common_window_s=price.horizon, remaining_length_m=round(125 - price.flown, 2),
                      incumbent=incumbent, observations=observations,
                      old_point_revisit_estimates=memories[:4], offered_nodes=nodes,
                      required_groups=prepared['required_groups'],
                      notifications=notifications,
                      required_output=dict(node_ids=['offered IDs covering required groups'], new_xy=[],
                                           reason='cite actual measurements and tradeoff', trend='conditional forecast, avoid source claims'))
        write(folder / 'public_packet.json', packet)
        began = time.perf_counter()
        write(folder / 'request.json', dict(requested_utc=utc(), started_perf_counter=began,
                                           packet_sha256=digest(packet), timeout_s=240,
                                           fork_turns='none', tools_prohibited=True))
        atomic(self.out / 'pending.json', dict(request=str(folder.relative_to(self.out)), status='waiting'))
        print('WAITING_FOR_SCIENTIFIC_ACTOR', folder / 'public_packet.json', flush=True)
        response = folder / 'response.json'
        while not response.exists():
            if time.perf_counter() - began > 240:
                write(folder / 'timeout.json', dict(wall_s=time.perf_counter() - began, utc=utc()))
                raise TimeoutError('scientific actor response deadline')
            time.sleep(.2)
        raw = response.read_text()
        elapsed = time.perf_counter() - began
        write(folder / 'receipt.json', dict(received_utc=utc(), elapsed_s=elapsed,
                                           raw_sha256=digest(raw.encode()), exact_model=None, tokens=None, cost=None))
        value = json.loads(raw)
        if set(value) != {'node_ids', 'new_xy', 'reason', 'trend'}:
            raise ValueError('actor must return node_ids,new_xy,reason,trend')
        if not all(isinstance(value[k], str) and 0 < len(value[k]) <= 1500 for k in ('reason', 'trend')):
            raise ValueError('brief reason and trend required')
        proposal = parse_proposal(json.dumps({k: value[k] for k in ('node_ids', 'new_xy')}),
                                  price, prepared, incumbent)
        proposal['numeric'] = False
        atomic(self.out / 'pending.json', dict(status='running', last_request=self.calls))
        return proposal, dict(proposal=proposal, raw=value, request_envelope_s=elapsed,
                              public_packet_sha256=digest(packet), actor_context='fresh, public packet only')


def complete_acceptance(model, now, old_motion, chosen, audit):
    prefix, initial, limit = old_motion.continuation(now)
    candidates = []
    for row in audit['candidates']:
        motion = Trajectory(row['xy'], row['speed_mps'], 3., now, initial, limit)
        xy, times, ds = motion.quadrature(motion.duration, step=.5)
        mean, std, codes = model.predict(xy, times)
        peak = float(np.max(mean + 1.281551565545 * std) + 70.)
        candidates.append(dict(row=row, peak_q90_margin_db=peak, unknown=int(sum(codes >= 2))))
    supported = [c for c in candidates if not c['unknown']]
    safe = [c for c in supported if c['peak_q90_margin_db'] < 0.]
    best = min(safe or supported or candidates,
               key=lambda c: (max(0., c['peak_q90_margin_db']), c['row']['proxy'], c['row']['travel_s']))
    return best['row'], dict(selected=best['row']['id'], selection='full-route model risk first, then unchanged common-window price',
                            original_numeric_choice=chosen['id'], prediction_is_safety_certificate=False,
                            candidates=[{k: v for k, v in c.items() if k != 'row'} | {'id': c['row']['id']} for c in candidates])


def execute(run_id):
    from .radio_world import RadioWorld
    from .onboard_run import execute as fly
    out = folder_for(run_id)
    if (out / 'flight.json').exists():
        raise FileExistsError('flight already recorded; use a new run for retries')
    registration = read(out / 'registration.json')
    for name, sha in registration['frozen_sha256'].items():
        if digest((ROOT / name).read_bytes()) != sha:
            raise ValueError('implementation changed after registration: ' + name)
    prior = SpectrumPrior(np.load(out / 'initial_spectrum.npy')) if (out / 'initial_spectrum.npy').exists() else None
    fit_records = []

    def fit_model(history, now):
        model = PriorMemoryGP(history, geometry(), now, settings()[2], prior)
        fit_records.append(dict(t=now, used_count=len(model.history), history_sha256=digest(history),
                                first_time_s=history[0]['time_seconds'] if history else None,
                                last_time_s=history[-1]['time_seconds'] if history else None))
        return model

    proposer = ScientificProposer(out)
    spec = read(out / 'private_scenario.json')
    record = fly(RadioWorld(spec), spec['seed'], 'branch_retreat', rrt_samples=96, wall_s=1200.,
                 proposer=proposer, max_events=12, fit_model=fit_model,
                 initial_route=read(out / 'initial_plan.json')['selected']['route'],
                 accept_branch=complete_acceptance, max_proposer_calls=2, frame_period=.5)
    record.update(arm='prior_memory_llm', initial_prior_active=prior is not None, initial_prior_time_s=0.,
                  fit_audit=fit_records, prior_sha256=registration['prior_sha256'])
    write(out / 'flight.json', record)
    atomic(out / 'pending.json', dict(status='finished', stop=record['metrics']['stop']))
    print('FLIGHT_FINISHED', record['metrics'], record['failure'], flush=True)
    return out


def audit(run_id):
    out = folder_for(run_id)
    record = read(out / 'flight.json')
    history = [dict(position_m=r['xy'], time_seconds=r['t'], interference_dbm=r['margin_db'] - 70.)
               for r in record['observations']]
    prior = SpectrumPrior(np.load(out / 'initial_spectrum.npy')) if (out / 'initial_spectrum.npy').exists() else None
    now = record['metrics']['T']
    full = PriorMemoryGP(history, geometry(), now, settings()[2], prior)
    recent = [r for r in history if r['time_seconds'] >= now - 15.]
    ablated = PriorMemoryGP(recent, geometry(), now, settings()[2], prior)
    probes = np.asarray([r['position_m'] for r in history[:min(5, len(history))]])
    times = np.full(len(probes), now)
    mean, std, codes = full.predict(probes, times)
    removed_mean = ablated.predict(probes, times)[0]
    row = dict(raw_points=len(history), fit_points=len(full.history), earliest_time_s=history[0]['time_seconds'],
               all_received_points_used=all(f['used_count'] == int(round(f['t'])) + 1 for f in record['fit_audit'][1:]),
               revisit_estimates=full.memory_snapshot(),
               remove_points_older_than_15s=dict(audit_only=True, retained_points=len(recent),
                     xy=probes.tolist(), full_mean_dbm=mean.tolist(), full_std_db=std.tolist(),
                     full_source_codes=codes.tolist(), ablated_mean_dbm=removed_mean.tolist(),
                     max_mean_change_db=float(np.max(np.abs(mean - removed_mean)))),
               prior_retained=prior is not None, prior_sha256=record['prior_sha256'])
    write(out / 'memory_audit.json', row)
    from .radio_world import RadioWorld
    world = RadioWorld(read(out / 'private_scenario.json'))
    from .outcome import MissionTracker, MissionRules
    from .link import reference_link
    tracker = MissionTracker(MissionRules(reference=reference_link().reference, objective='distance_power'))
    for p in record['executed']:
        margin = reference_link().reference.to_margin(world.truth(p['xy'], p['t']))
        tracker.observe_executed(p['t'], p['xy'], margin,
                                 goal_reached=math.dist(p['xy'], [110., 50.]) < 1e-7)
    verified = tracker.metrics() if tracker.reason else None
    if verified is None and record['metrics']['arrived']:
        raise AssertionError('arrival audit failed')
    if verified and abs(verified['L_plus_power_ds'] - record['metrics']['L_plus_power_ds']) > 1e-7:
        raise AssertionError('actual cost audit mismatch')
    write(out / 'verification.json', dict(executed_points=len(record['executed']), actual_recomputed=verified,
                                         all_geometry_legal=all(geometry().edge_free(a['xy'], b['xy'])
                                             for a, b in zip(record['executed'], record['executed'][1:])),
                                         source_sha256=digest((out / 'private_scenario.json').read_bytes()),
                                         causal_1Hz_readouts=True, memory_audit='memory_audit.json'))
    return out


def render(run_id):
    from .onboard_replay import export
    out = folder_for(run_id)
    export(read(out / 'flight.json'), out / 'navigation.gif')
    return out
