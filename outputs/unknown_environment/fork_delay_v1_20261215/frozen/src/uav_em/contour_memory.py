"""Post-flight causal diagnostics on fixed tracks. No new simulated decisions."""
import math
import numpy as np

from .contour_bank import Bank
from .contour_trial import plan
from .fork_course import CASES, geometry
from .fork_planner import route_ok
from .io import read
from .point_belief import Belief
from .radio_world import RadioWorld

AGES = (6, 12, 18)


def predictions(public, points, now, xy):
    """Estimate current latent dBm. Local averaging uses one sample interval of flight range."""
    xy = np.asarray(xy)
    pos = np.asarray([p['xy'] for p in points])
    age = now - np.array([p['t'] for p in points])
    distance2 = ((xy[:, None, :] - pos)**2).sum(axis=2)
    w = np.exp(-distance2/(2*5.**2) - age/6.)
    values = np.array([p['dbm'] for p in points])
    estimates = dict(local=w@values/w.sum(axis=1))
    for key, history in [('full',points), ('six',points[-6:])]:
        bank = Bank(public, history, now)
        # Conditional mean in dBm for each peak, then average over hypotheses.
        estimates['bank_'+key] = (bank.offsets(xy)@bank.weights.sum(axis=1)
                                 + np.sum(bank.level*bank.weights))
        gp = Belief(history, now)
        estimates['gp_'+key] = gp.predict(np.c_[xy,np.full(len(xy),now)])[0]
    return estimates


def memory_rows(public, points, world):
    rows = []
    for i, current in enumerate(points):
        t = current['received']
        history = points[:i+1]
        at = {t-p['t']:p for p in history}
        ages = [k for k in AGES if k in at]
        if not ages:
            continue
        xy = [at[k]['xy'] for k in ages]
        estimates = predictions(public, history, t, xy)
        truth = world.truth(np.array(xy), t)
        for j, k in enumerate(ages):
            pred = {key:float(v[j]) for key,v in estimates.items()}
            pred['carry'] = at[k]['dbm']
            rows.append(dict(t=t, age=k, xy=xy[j], truth=float(truth[j]), dbm=pred))
    return rows


def route_rows(public, flight):
    """Condition both fits on the executed prefix and exactly the same feasible suffixes."""
    geo = geometry(public)
    motion = route_ok(geo, public['initial'], 0., 0., 0.)
    rows = []
    for i, event in enumerate(flight['events']):
        t = event['now']
        points = [p for p in flight['points'] if p['received']<=t]
        pos = [v['xy'] for v in flight['executed'] if v['t']<=t]
        length = sum(math.dist(x,y) for x,y in zip(pos,pos[1:]))
        row = dict(t=t)
        for key, history in [('full',points), ('six',points[-6:])]:
            model = Belief(history,t)
            selected, node = plan(public, geo, 'blend', model, history, motion, length,
                                  event['warning'], flight['events'][:i])
            if [s['xy'] for s in node['scored']] != [s['xy'] for s in event['scored']]:
                raise ValueError('candidate set changed')
            if key == 'full':
                if node['chosen']['id'] != event['chosen']['id'] or any(
                        abs(a['predicted_T_I']-b['predicted_T_I'])>1e-7
                        for a,b in zip(node['scored'],event['scored'])):
                    raise ValueError('could not reproduce archived pricing')
                actual = selected
            row[key] = dict(choice=node['chosen']['id'], channel=node['chosen']['channel'],
                            costs=[s['predicted_T_I'] for s in node['scored']])
        motion = actual
        rows.append(row)
    return rows


def study(source):
    cases = {}
    for case in CASES:
        folder = source/case
        public = read(folder/'layout.json')
        flight = read(folder/'blend/flight.json')
        routes = route_rows(public,flight)
        rows = memory_rows(public, flight['points'], RadioWorld(read(folder/'private.json')))
        cases[case] = dict(samples=rows, routes=routes)
    summary = {}
    for k in AGES:
        rows = [r for c in cases.values() for r in c['samples'] if r['age']==k]
        mae = {key:float(np.mean([abs(r['dbm'][key]-r['truth']) for r in rows]))
               for key in rows[0]['dbm']}
        summary[str(k)] = dict(n=len(rows), mae_db=mae)
    routes = [r for c in cases.values() for r in c['routes']]
    counts = {key:sum(r['full'][key]!=r['six'][key] for r in routes)
              for key in ('choice','channel')}
    print(summary, len(routes), counts, flush=True)
    return dict(ages=summary, n_nodes=len(routes), differences=counts, cases=cases)
