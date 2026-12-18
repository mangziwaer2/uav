"""Frozen developmental trial, simulator separated from the point-only controller."""
import json
import math
import re
import time

import numpy as np
from .io import ROOT, read, write, digest, utc
from .mission import NOMINAL, geometry
from .link import reference_link
from .outcome import MissionRules, MissionTracker
from .point_belief import Belief
from .point_branches import feasible, decide, GOAL
from .radio_world import RadioWorld

BASE = ROOT / 'outputs/unknown_environment'
ARMS = ('fixed', 'numeric', 'assisted')
LIMIT = reference_link().interference_limit_dbm


def register(folder, experiment=None):
    folder.mkdir()
    files = [ROOT/'run.py', *sorted((ROOT/'src/uav_em').glob('*.py'))]
    files += [ROOT/'AGENTS.md', ROOT/'docs/point_flight.md', BASE/'private_scenario.json']
    if experiment:
        files.append(ROOT/'docs/alarm_tree.md')
    sums = {}
    for f in files:
        data = f.read_bytes()
        dest = folder/'frozen'/f.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        sums[str(f.relative_to(ROOT))] = digest(data)
    if experiment:
        write(folder/'registration.json', dict(utc=utc(), sha256=sums, **experiment))
        return
    write(folder/'registration.json', dict(utc=utc(), sha256=sums, arms=ARMS,
          prior=None, objective='T+integral 10^((I_dBm+80)/10)dt',
          link='continue cached route offline, independent strict prefix',
          max_events=12, max_requests=2, request_timeout=240, window=8, cooldown=4,
          max_refinements=12, motion='5 m/s, 3 m/s^2', initial=NOMINAL))


def validate_answer(raw, offered):
    try:
        answer = json.loads(raw)
        slots = answer['choice']
        if (set(answer) == {'choice', 'shape', 'state', 'reason'}
            and isinstance(slots, list) and len(slots) == len(set(slots)) == 2
            and all(s in offered for s in slots)
            and all(isinstance(answer[k], str) and 0 < len(answer[k]) < 900
                    for k in ('shape', 'state', 'reason'))):
            return slots
    except (ValueError, KeyError, TypeError):
        pass
    return []


class Actor:
    def __init__(self, out):
        self.out = out
        self.calls = 0

    def __call__(self, packet):
        self.calls += 1
        path = self.out/'requests'/f'D{self.calls:03d}'
        path.mkdir(parents=True)
        # Restricted summary as transmitted, with no hidden full-precision inputs.
        def compact(row):
            return [row['family'], *[round(row[k], 2) for k in
                    ('time', 'window_I', 'tail_I', 'peak_sd', 'predicted_off_s')],
                    round(row.get('info', 0.), 3), np.round(row['xy'], 1).tolist()]
        public = dict(t=packet['now'], remaining_m=round(packet['remaining_m'], 2),
                      points=packet['points_t_x_y_dbm'], field=packet['field'],
                      alert=packet['warning'], routes=[compact(packet['keep'])] +
                      [compact(v) for v in packet['pilots'].values()])
        write(path/'public.json', public)
        start = time.perf_counter()
        write(path/'request.json', dict(utc=utc(), packet_hash=digest(public),
              fork_turns='none', tools='prohibited by instruction only',
              platform_injection='AGENTS.md and platform instructions may be visible',
              timeout_s=240, exact_model=None, tokens=None, fee=None))
        print('WAITING', path, flush=True)
        response = path/'raw.txt'
        while not response.exists() and time.perf_counter() - start < 240:
            time.sleep(.2)
        elapsed = time.perf_counter() - start
        raw = response.read_text() if response.exists() else ''
        slots = validate_answer(raw, packet['pilots']) if elapsed <= 240 else []
        result = dict(wall_s=elapsed, timeout=elapsed > 240, choice=slots, valid=bool(slots),
                      request=path.name, raw_sha=digest(raw.encode()), received=utc())
        write(path/'receipt.json', result)
        return result


def accounting(flight):
    rows = flight['executed']
    tracker = MissionTracker(MissionRules(reference=reference_link().reference))
    total_I = length = 0.
    intervals = []
    opened = None
    for j, r in enumerate(rows):
        margin = r['truth_dbm'] - LIMIT
        if tracker.reason is None:
            tracker.observe_executed(r['t'], r['xy'], margin,
                                     goal_reached=r['xy'] == GOAL)
        if j:
            prev = rows[j-1]
            dt = r['t'] - prev['t']
            if not 0 < dt <= .05000001:
                raise ValueError('execution step')
            total_I += .5 * dt * (10.**((prev['truth_dbm']+80.)/10.) +
                                  10.**((r['truth_dbm']+80.)/10.))
            length += math.dist(prev['xy'], r['xy'])
        if margin > 0. and opened is None:
            opened = r['t']
        if opened is not None and (margin <= 0. or j == len(rows)-1):
            intervals.append([opened, r['t']])
            opened = None
    if tracker.reason is None:
        tracker.terminate('mission_constraint')
    duration = rows[-1]['t']
    arrived = rows[-1]['xy'] == GOAL and duration <= 90 and length <= 125 + 1e-7
    return dict(T=duration, I=total_I, T_I=duration+total_I if arrived else None,
                length=length, arrived=arrived, energy_wh=duration*350./3600.,
                offline_s=sum(b-a for a,b in intervals),
                longest_s=max([b-a for a,b in intervals], default=0.),
                intervals=intervals, strict=tracker.metrics())


def fly(folder, arm, spec, controller=None):
    out = folder / arm
    out.mkdir(exist_ok=controller is not None)
    start = time.perf_counter()
    world = RadioWorld(spec)
    motion = feasible(NOMINAL, 0., 0.)
    if not motion:
        raise ValueError('invalid original route')
    actor = Actor(out)
    rows, points, events, fits = [], [], [], []
    last_event = -10.
    length = 0.
    for step in range(1801):
        t = min(step/20., motion.end_s)
        xy, speed, _ = motion.state(t)
        dbm = world.truth(xy, t)
        online = dbm <= LIMIT
        if rows:
            length += math.dist(rows[-1]['xy'], xy)
        rows.append(dict(t=t, xy=xy, truth_dbm=dbm, speed=speed, online=online))
        if xy == GOAL or t >= 90. or length > 125.0000001:
            break
        if step % 20:
            continue
        noise = np.random.default_rng(np.random.SeedSequence([spec['seed'], step//20, 905])).normal()
        points.append(dict(t=t, received=t, xy=xy, dbm=dbm+noise))
        model = (controller.model if controller else Belief)(points, t)
        warn = model.warning(motion)
        if controller:
            motion, event = controller.step(model, points, motion, length, online, warn)
            if event:
                events.append(event)
        elif (arm != 'fixed' and online and warn['alert'] and t-last_event >= 4.
                and len(events) < 12 and motion.end_s-t > 2.):
            ask = actor if arm == 'assisted' and actor.calls < 2 else None
            motion, event = decide(model, points, motion, length, warn, ask)
            events.append(event)
            last_event = t
        first = model.predict([[*points[0]['xy'], t]])
        summary = model.summary(xy)
        fits.append(dict(t=t, used=len(model.x), history_hash=digest(points), online=online,
                         warning=warn, first_now=[float(first[0][0]), float(first[1][0])],
                         queries=model.calls, field=summary))
    flight = dict(arm=arm, executed=rows, points=points, events=events, fits=fits,
                  wall_s=time.perf_counter()-start, llm_calls=actor.calls)
    if controller:
        flight.update(controller.details())
    flight['metrics'] = accounting(flight)
    write(out/'flight.json', flight)
    print(arm, flight['metrics'], 'requests', flight['llm_calls'], flush=True)


def audit(folder, spec):
    world = RadioWorld(spec)
    geo = geometry()
    for arm in ARMS:
        flight = read(folder/arm/'flight.json')
        rows = flight['executed']
        assert accounting(flight) == flight['metrics']
        assert len(flight['fits']) == len(flight['points'])
        for j, fit in enumerate(flight['fits']):
            assert fit['history_hash'] == digest(flight['points'][:j+1])
            assert fit['used'] == j+1
            p = flight['points'][j]
            noise = np.random.default_rng(np.random.SeedSequence([spec['seed'], j, 905])).normal()
            assert p['received'] == p['t'] == j
            assert p['dbm'] == world.truth(p['xy'], j) + noise
        events = {e['now']: e for e in flight['events']}
        motion = feasible(NOMINAL, 0., 0.)
        for r in rows:
            t = r['t']
            assert motion.state(t)[0] == r['xy']
            assert r['truth_dbm'] == world.truth(r['xy'], t)
            assert r['online'] == (r['truth_dbm'] <= LIMIT)
            if t in events:
                e = events[t]
                assert r['online'] and e['warning']['alert']
                assert e['chosen'] == min(e['scored'], key=lambda c:c['predicted_T_I'])
                if e['changed']:
                    motion = feasible(e['chosen']['xy'], t, 0., r['speed'])
                    assert motion
        assert all(geo.edge_free(a['xy'], b['xy']) for a,b in zip(rows, rows[1:]))
        print(arm, 'verified', len(rows), len(flight['points']), len(events))
    write(folder/'audit.json', dict(verified=list(ARMS), utc=utc()))


def run(run_id, stage):
    if not re.fullmatch('[a-zA-Z0-9_-]+', run_id):
        raise ValueError('invalid trial name')
    folder = BASE/run_id
    if stage == 'prepare':
        return register(folder)
    registration = read(folder/'registration.json')
    spec = read(folder/'frozen/outputs/unknown_environment/private_scenario.json')
    if stage == 'render':
        from .point_replay import render
        return render(folder, spec, ARMS)
    for path, sha in registration['sha256'].items():
        if digest((ROOT/path).read_bytes()) != sha or digest((folder/'frozen'/path).read_bytes()) != sha:
            raise ValueError(f'changed since registration: {path}')
    if stage == 'audit':
        return audit(folder, spec)
    fly(folder, stage, spec)
