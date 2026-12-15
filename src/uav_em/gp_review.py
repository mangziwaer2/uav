"""Paired GP diagnostics on archived fixed routes. No planner or simulator calls."""
import re
from statistics import mean

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr

from .contour_trial import PARENT
from .contour_bank import Bank
from .cooperative import Trajectory
from .fork_course import CASES
from .io import ROOT, digest, read, write
from .point_belief import Belief, HYPOTHESES, kernel
from .point_flight import BASE
from .radio_world import RadioWorld

SOURCE = BASE/'contours_v2_20261214'
THRESHOLD = -76.


def predict_window(points, now, motion):
    model = Belief(points, now)
    times = np.arange(now, min(motion.end_s, now+8.)+1e-7, .5)
    q = np.array([[*motion.state(t)[0],t] for t in times])
    q = q[np.linalg.norm(q[:,:2]-q[0,:2], axis=1)<=18.]
    # Retain the individual conditional distributions for the teaching example.
    means, variances = [], []
    for scales, factor, alpha in model.components:
        cross = kernel(model.x,q,scales)
        projection = solve_triangular(factor,cross,lower=True)
        means.append(-85.+alpha@cross)
        variances.append(np.maximum(0.,36.-(projection**2).sum(axis=0)))
    m = np.array(means)
    sd = np.sqrt(variances).clip(min=1e-5)
    mu, sigma, _, outage, _ = model.predict(q)
    tail = ndtr((m-THRESHOLD)/sd)
    probs = dict(zip(HYPOTHESES,tail))
    probs['equal'] = tail.mean(axis=0)
    probs['adaptive'] = model.w@tail
    probs['moment'] = ndtr((mu-THRESHOLD)/sigma.clip(min=1e-5))
    upper = mu+1.282*sigma
    j = int(upper.argmax())
    alerts = {key:bool(p.max()>=.1) for key,p in probs.items() if key!='moment'}
    alerts['current'] = bool(upper[j]>=THRESHOLD)
    return dict(now=now, q=q.tolist(), peak=j, alerts=alerts,
                weights=model.w.tolist(), means=m.tolist(), sd=sd.tolist(),
                mu=mu.tolist(), sigma=sigma.tolist(), upper=upper.tolist(),
                p70=outage.tolist(), p76={k:v.tolist() for k,v in probs.items()})


def score(windows):
    # Only strictly future points count for prediction. Alarming includes now.
    errors = {}
    for key in windows[0]['p76']:
        squares = []
        for row in windows:
            target = np.array(row['truth'][1:])>THRESHOLD
            squares.extend((np.array(row['p76'][key][1:])-target)**2)
        errors[key] = float(np.mean(squares))
    alarms = {}
    for method in windows[0]['alerts']:
        counts = dict(tp=0, fp=0, tn=0, fn=0)
        first = None
        for row in windows:
            warn = row['alerts'][method]
            if warn and first is None:
                first = row['now']
            event = max(row['truth'])>THRESHOLD
            counts[('t' if warn==event else 'f')+('p' if warn else 'n')] += 1
        alarms[method] = dict(first=first, **counts)
    return dict(brier=errors, alerts=alarms, windows=len(windows), future_points=len(squares))


def fixed_windows(flight, layout):
    motion = Trajectory(layout['initial'],5.,3.,0.,0.)
    a,_,c,_ = layout['center']
    trace = {v['t']:v for v in flight['executed']}
    windows = []
    for i, point in enumerate(flight['points']):
        now = point['received']
        if i<4 or point['xy'][0]>=(a+c)/2 or not trace[now]['online']:
            continue
        row = predict_window(flight['points'][:i+1],now,motion)
        warning = flight['fits'][i]['warn']
        if (warning['alert']!=row['alerts']['current'] or
                not np.allclose(warning['xy_t'],row['q'][row['peak']])):
            raise ValueError('archived trigger mismatch')
        if not all(np.allclose(trace[t]['xy'],[x,y]) for x,y,t in row['q']):
            raise ValueError('fixed trajectory mismatch')
        row['truth'] = [trace[t]['truth_dbm'] for x,y,t in row['q']]
        windows.append(row)
    return windows


def site_grids(public):
    # Bank samples a 3x3 lattice 1 m inside each rectangle. These six
    # sampling rectangles give a uniform 9x6 grid at cell centers.
    dx,dy = 120./9.,100./6.
    tiles = [[x+dx/2-1,y+dy/2-1,x+2.5*dx+1,y+2.5*dy+1]
             for x in (0.,40.,80.) for y in (0.,50.)]
    return dict(buildings=public['walls'], uniform=tiles, mixed=public['walls']+tiles)


def site_review(public, flight, spec, expected):
    t = next(r['t'] for r in flight['fits'] if r['t']>=4. and r['online'] and r['warn']['alert'])
    points = [p for p in flight['points'] if p['received']<=t]
    x,y = points[-1]['xy']
    q = np.array([[u,v] for u in np.arange(x+2,min(x+30,119.)+1e-6,2)
                  for v in np.arange(max(0.,y-20),min(100.,y+20)+1e-6,2)])
    result = []
    for name, grid in site_grids(public).items():
        bank = Bank(dict(walls=grid),points,t)
        for dt in (0.,3.):
            p = bank.probability(q,dt)
            actual = RadioWorld(spec).truth(q,t+dt)>-80.
            union = int(((p>=.5)|actual).sum())
            brier = float(np.mean((p-actual)**2))
            if name=='buildings':
                ref = next(r for r in expected if r['method']=='bank' and r['horizon']==dt)
                if t!=ref['t'] or abs(brier-ref['brier'])>1e-10:
                    raise ValueError('archived score mismatch')
            result.append(dict(method=name, t=t, horizon=dt, n=len(q), sites=len(bank.sites),
                               brier=brier, iou=int(((p>=.5)&actual).sum())/union if union else None))
    return result


def plot_example(row, dest):
    from matplotlib import font_manager, rc_context
    from matplotlib.figure import Figure
    from .point_replay import FONT
    font_manager.fontManager.addfont(FONT)
    family = font_manager.FontProperties(fname=FONT).get_name()
    t = np.array(row['q'])[:,2]
    p = 100*np.array(row['p76']['adaptive'])
    u = np.array(row['upper'])
    with rc_context({'font.family':family, 'font.size':11, 'axes.spines.top':False,
                     'axes.spines.right':False, 'axes.spines.left':False, 'axes.spines.bottom':False}):
        fig = Figure(figsize=(11,4.4), layout='constrained')
        left, right = fig.subplots(1,2)
        fig.suptitle('第 8 秒沿原航线外推    /    A_front  ·  已收到 9 个点测',fontsize=16)
        for ax in (left,right):
            ax.grid(axis='y',color='#dde5e9')
            ax.set_axisbelow(True)
            ax.set_xticks(t)
            ax.tick_params(length=0,pad=6)
            ax.set_xlabel('原航线预计到达时刻（秒）')
        left.set_title('功率上界与预警门限（dBm）',loc='left')
        left.plot(t,row['mu'],'.-',label='混合均值',color='#52758e')
        left.plot(t,u,'o-',color='#007968',label='均值 + 1.282 倍标准差')
        left.axhline(THRESHOLD,ls='--',color='#bc532b',label='预警门限 −76')
        left.set_ylim(-84.6,-72.6)
        left.legend(loc='lower left',frameon=False,fontsize=10)
        right.set_title('总干扰超过 −76 dBm 的概率（%）',loc='left')
        right.plot(t,p,'o-',color='#007968',label='八个分量的概率加权')
        right.plot(t,100*np.array(row['p76']['moment']),'.--',color='#bc532b',label='单高斯近似')
        right.set_ylim(-1,23)
        right.legend(loc='lower right',frameon=False,fontsize=10)
        for ax, values in ((left,u),(right,p)):
            i = values.argmax()
            ax.annotate(f'{t[i]:g} s   {values[i]:.2f}',(t[i],values[i]),
                        xytext=(0,13),textcoords='offset points',ha='center',color='#006455')
        with (dest/'example.png').open('xb') as stream:
            fig.savefig(stream,format='png',dpi=150)


def run(run_id):
    if not re.fullmatch('[a-zA-Z0-9_-]+', run_id):
        raise ValueError('invalid output name')
    dest = BASE/run_id
    reg = read(SOURCE/'registration.json')
    for name in ('point_belief','cooperative','contour_bank','radio_world'):
        rel = f'src/uav_em/{name}.py'
        if digest((ROOT/rel).read_bytes())!=reg['files'][rel]:
            raise ValueError(f'changed implementation {rel}')
    cases, summaries, inputs, sites = {}, {}, {}, {}
    expected = read(SOURCE/'audit.json')['forecasts']
    for case in CASES:
        rel = f'{case}/fixed/flight.json'
        layout = read(SOURCE/case/'layout.json')
        sha = digest((PARENT/rel).read_bytes())
        if sha!=reg['archived'][rel] or digest(layout)!=reg['inputs'][case][0]:
            raise ValueError(f'changed input {case}')
        spec = read(SOURCE/case/'private.json')
        if digest(spec)!=reg['inputs'][case][1]:
            raise ValueError(f'changed evaluation field {case}')
        inputs[case] = dict(flight=sha,layout=digest(layout),field=digest(spec))
        flight = read(PARENT/rel)
        rows = fixed_windows(flight,layout)
        sites[case] = site_review(layout,flight,spec,expected[case])
        cases[case] = rows
        summaries[case] = score(rows)
    brier = {key:mean(r['brier'][key] for r in summaries.values())
             for key in summaries[CASES[0]]['brier']}
    counts = {key:{k:sum(r['alerts'][key][k] for r in summaries.values())
                   for k in ('tp','fp','tn','fn')} for key in summaries[CASES[0]]['alerts']}
    totals = dict(brier=brier, counts=counts, windows=sum(s['windows'] for s in summaries.values()),
                  future_points=sum(s['future_points'] for s in summaries.values()))
    dest.mkdir()
    write(dest/'review.json',dict(inputs=inputs, archive=PARENT.name, threshold=THRESHOLD,
          code_sha=digest((ROOT/'src/uav_em/gp_review.py').read_bytes()),
          names=list(HYPOTHESES), scales=HYPOTHESES, totals=totals, summary=summaries, cases=cases,
          site_scores=sites))
    plot_example(next(row for row in cases['A_front'] if row['alerts']['current']),dest)
    print(totals)
