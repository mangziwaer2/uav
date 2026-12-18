"""Matched delivery delays with unchanged point measurements and radio worlds."""
from collections import Counter
import re
from statistics import mean

from .contour_replay import delay_name, render
from .contour_trial import prepare, verified_registration
from .delay_planner import DelayedForks, propose
from .fork_course import CASES, geometry
from .fork_planner import route_ok
from .fork_trial import audit, fly
from .io import digest, read, write
from .point_belief import Belief
from .point_flight import BASE

REFERENCE = BASE/'contours_v2_20261214'
DELAYS = {'delay0': 0, 'delay1': 1, 'delay2': 2}


def verify(folder, public, spec, delay, baseline):
    stats = audit(folder, public, spec)
    f = read(folder/'flight.json')
    assert f['delay_s'] == delay and f['llm_calls'] == 0
    if delay == 0:
        assert f['executed'] == baseline['executed']
    requests = f['requests']
    assert len(requests) <= 12
    first = baseline['events'][0]['now'] if baseline['events'] else None
    assert (requests[0]['sent'] if requests else None) == first
    if first is not None:
        assert f['executed'][:int(20*first)+1] == baseline['executed'][:int(20*first)+1]
    geo = geometry(public)
    motion = route_ok(geo, public['initial'], 0., 0., 0.)
    mid = (public['center'][0] + public['center'][2])/2
    events = {e['now']: e for e in f['events']}
    version = 0
    count = 0
    for i, point in enumerate(f['points']):
        state = f['executed'][20*i]
        eligible = state['online'] and state['xy'][0] < mid
        if i in events and delay:
            e = events[i]
            if e['changed']:
                motion = route_ok(geo, e['chosen']['xy'], i, 0., state['speed'])
                version += 1
        if not (eligible and i >= 4 and count < 12 and (count or f['fits'][i]['warn']['alert'])):
            continue
        req = requests[count]
        assert req['id'] == count and req['sent'] == point['t'] == req['observed_until']
        assert req['version'] == version and req['warning'] == f['fits'][i]['warn']
        history = f['points'][:i+1]
        replay = propose(public, geo, Belief(history, point['t']), history, motion,
                         req['sent_length'], delay)
        assert all(req[k] == v for k,v in replay.items())
        due = i + delay
        if due >= len(f['points']):
            assert req['status'] == 'flight_ended'
        else:
            assert req['checked_at'] == due
            arrival = f['executed'][20*due]
            assert arrival['xy'] == req['actual_xy']
            if not arrival['online']:
                assert req['status'] == 'offline'
            elif arrival['xy'][0] >= mid:
                assert req['status'] == 'past_midpoint'
            elif any(e['changed'] for t,e in events.items() if i < t < due):
                assert req['status'] == 'superseded'
            else:
                e = events[due]
                assert req['status'] == ('changed' if e['changed'] else 'hold')
                assert req['id'] == e['request_id'] and req['scored'] == e['scored']
                assert e['chosen'] == req['chosen'] and req['xy'] == arrival['xy']
                assert e['observed_until'] == i
                if not delay and e['changed']:
                    motion = route_ok(geo, e['chosen']['xy'], i, 0., state['speed'])
                    version += 1
        count += 1
    assert count == len(requests)
    statuses = Counter(q['status'] for q in requests)
    assert statuses['hold'] + statuses['changed'] == len(f['events']) == len(events)
    return dict(stats, sent=count, statuses=dict(statuses), first_sent=first,
                first_advance_m=requests[0].get('flown_m') if requests else None,
                planning_wall_s=sum(q['wall_s'] for q in requests),
                flight_sha=digest((folder/'flight.json').read_bytes()))


def summary(table):
    results = {}
    for arm in DELAYS:
        rows = [table[c][arm] for c in CASES]
        arrived = sum(r['arrived'] for r in rows)
        totals = sum((Counter(r['statuses']) for r in rows), Counter())
        results[arm] = dict(arrived=arrived, offline_s=sum(r['offline_s'] for r in rows),
                            sent=sum(r['sent'] for r in rows), statuses=dict(totals),
                            avg_wall_s=mean(r['wall_s'] for r in rows),
                            swaps=sum(r['actual_side'] != r['initial_side'] for r in rows))
        for key in ('T','I','T_I'):
            results[arm][key] = mean(r[key] for r in rows) if arrived == len(rows) else None
    return results


def index(root, table):
    lines = ['# GP 与等效源融合的固定时延回放', '',
             '表内为全程 T + I（秒），点击数值打开双图。时延为仿真假设，未调用模型。', '',
             '左图为事后真场，右图为机上已收点测对应的等效源超阈概率诊断。'
             '橙圈标出当前航线最早在途请求的预计接管点，金线为已生效路线，紫虚线为回传的备选。'
             '接管后仍需制动才能转向。', '',
             '| 场景 | 0 s | 1 s | 2 s |', '|---|---:|---:|---:|']
    for case, rows in table.items():
        cells = [case]
        for arm, delay in DELAYS.items():
            cost = rows[arm]['T_I']
            label = f'{cost:.2f}' if cost is not None else '未到达'
            cells.append(f'[{label}]({case}/{arm}/{delay_name(delay)})')
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines.extend(['', '[数值核验](audit.json) · [登记](registration.json)'])
    with (root/'README.md').open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(lines)+'\n')


def run(run_id, stage):
    if not re.fullmatch('[a-zA-Z0-9_-]+',run_id):
        raise ValueError('invalid directory name')
    root = BASE/run_id
    if stage == 'prepare':
        hashes = {c:digest((REFERENCE/c/'blend/flight.json').read_bytes()) for c in CASES}
        return prepare(root, protocol=dict(methods=list(DELAYS), delays=DELAYS, actor_cases=[],
                       planner='blend', calls=0, reference=REFERENCE.name, baseline=hashes,
                       schedule='1 Hz, deliver before send, reject stale versions, 12 submissions'))
    reg = verified_registration(root)
    if reg.get('delays') != DELAYS:
        raise ValueError('unregistered delay protocol')
    table = read(root/'audit.json')['cases'] if stage == 'render' else {}
    for case in CASES:
        folder = root/case
        public, spec = (read(folder/name) for name in ('layout.json','private.json'))
        if [digest(public), digest(spec)] != reg['inputs'][case]:
            raise ValueError('changed input '+case)
        if stage == 'numeric':
            for arm, delay in DELAYS.items():
                if not (folder/arm/'flight.json').exists():
                    fly(folder/arm, public, spec, arm, controller=DelayedForks(delay))
        elif stage == 'audit':
            path = REFERENCE/case/'blend/flight.json'
            if digest(path.read_bytes()) != reg['baseline'][case]:
                raise ValueError('changed baseline '+case)
            baseline = read(path)
            table[case] = {arm:verify(folder/arm, public, spec, delay, baseline)
                           for arm,delay in DELAYS.items()}
        elif stage == 'render':
            for arm in DELAYS:
                if digest((folder/arm/'flight.json').read_bytes()) != table[case][arm]['flight_sha']:
                    raise ValueError('flight changed since audit')
            render(public, spec, [folder/arm for arm in DELAYS], folder, previous=False)
    if stage == 'audit':
        results = summary(table)
        write(root/'audit.json', dict(cases=table, summary=results))
        print(results)
    elif stage == 'render' and not (root/'README.md').exists():
        index(root, table)
