"""Causal contour experiments on the same six registered fork-course worlds."""
import re
import time
import numpy as np
from scipy.special import ndtr

from .alarm_trial import Awaiting
from .contour_bank import Bank
from .fork_course import CASES, side
from .fork_planner import Footprint, expand
from .fork_trial import fly, audit
from .io import ROOT, digest, read, utc, write
from .point_belief import Belief
from .point_flight import BASE
from .radio_world import RadioWorld

PARENT = BASE/'fork_course_v1_20261214'
ARMS = ('source','blend','budget')
PROBES = ('A_front','A_other')


def packet(bank, public, current, options):
    t=bank.t
    return dict(t=t,observed_until=t,block=public['center'],xy=np.round(current.state(t)[0],2).tolist(),
                stored=side(current.suffix(t),public),fields=bank.describe(public),
                seconds={k:round(min(m.end_s-t for _,m in options
                        if side(m.suffix(t),public)==k),2) for k in ('north','south')})


def shortlist(bank, public, motion, options, arm, actor, first):
    by_side={}
    for i,(_,m) in enumerate(options):
        name=side(m.suffix(bank.t),public)
        by_side.setdefault(name,[]).append(i)
    for ids in by_side.values():
        ids.sort(key=lambda i:options[i][1].end_s)
    result=None
    if arm not in ('budget','guided') or len(by_side)<2:
        return list(range(len(options))),result,None
    # Cheap numerical references, using only the effective sources.
    cost={}
    for k,ids in by_side.items():
        m=options[ids[0]][1]
        duration=m.end_s-bank.t
        dt=duration*np.array([1.,3.,5.])/6.
        xy=np.array([m.state(bank.t+s)[0] for s in dt])
        cost[k]=float(duration*(1.+bank.exposure(xy,dt).mean()))
    preferred=min(cost,key=cost.get)
    if actor and first:
        result=actor.ask(packet(bank,public,motion,options),['north','south'])
        preferred=result['choice'][0] if result['valid'] else None
    kept={0,*(v[0] for v in by_side.values())}
    if preferred:
        kept.update([i for i in by_side[preferred] if i not in kept][:3])
    return sorted(kept),result,cost


def score_segment(belief, bank, motion, start, end, arm):
    """Price a motion interval on the original observation clock."""
    now=belief.now
    grid=np.unique(np.r_[np.arange(start,end,.25),np.clip(now+8.,start,end),end])
    t=(grid[:-1]+grid[1:])/2
    xy=np.array([motion.state(s)[0] for s in t])
    ds=np.diff(grid)
    power=bank.exposure(xy,t-now)
    if arm!='source':
        power=.5*(power+belief.predict(np.c_[xy,t])[2])
    win=grid[1:]<=now+8.
    return dict(time=end-start,window_I=float(ds[win]@power[win]),
                tail_I=float(ds[~win]@power[~win]),predicted_T_I=float(end-start+ds@power))


def score_options(public, belief, bank, options, ids, start, arm):
    scored=[]
    for j,i in enumerate(ids):
        label,m=options[i]
        route=m.suffix(start)
        scored.append(dict(id=j,source_id=i,family=label,xy=route,channel=side(route,public),
                           **score_segment(belief,bank,m,start,m.end_s,arm)))
    return scored


def plan(public, geo, arm, belief, points, motion, length, warn, events, actor=None):
    now=belief.now
    options,rejected=expand(public,geo,motion,now,length)
    bank=Bank(public,points,now)
    ids,proposal,coarse=shortlist(bank,public,motion,options,arm,actor,not events)
    scored=score_options(public,belief,bank,options,ids,now,arm)
    best=min(scored,key=lambda r:r['predicted_T_I'])
    previous=events[-1] if events else None
    return options[best['source_id']][1],dict(now=now,parent=previous['node'] if previous else None,
          parent_choice=previous['chosen']['id'] if previous else None,node=len(events),
          xy=points[-1]['xy'],dbm=points[-1]['dbm'],t_received=points[-1]['received'],
          warning=warn,scored=scored,rejected=rejected,proposed=proposal,fields=bank.describe(public),
          chosen=best,changed=best['id']!=0,switch=best['channel']!=scored[0]['channel'],
          generated=len(options),coarse_cost=coarse,bank_queries=bank.calls)


def prepare(root, *, protocol=None):
    root.mkdir()
    parent=read(PARENT/'registration.json')
    hashes={}
    for path in [ROOT/'run.py',ROOT/'AGENTS.md',ROOT/'docs/contours.md',ROOT/'docs/fork_course.md',
                 *sorted((ROOT/'src/uav_em').glob('*.py'))]:
        rel=path.relative_to(ROOT)
        dest=root/'frozen'/rel
        dest.parent.mkdir(exist_ok=True,parents=True)
        data=path.read_bytes()
        with dest.open('xb') as stream:
            stream.write(data)
        hashes[str(rel)]=digest(data)
    archived={}
    for case in CASES:
        folder=root/case
        folder.mkdir()
        for i,name in enumerate(('layout.json','private.json')):
            data=(PARENT/case/name).read_bytes()
            if digest(data)!=parent['inputs'][case][i]:
                raise ValueError('parent hash mismatch')
            with (folder/name).open('xb') as stream:
                stream.write(data)
        for path in (PARENT/case).glob('*/flight.json'):
            archived[str(path.relative_to(PARENT))]=digest(path.read_bytes())
    if protocol is None:
        protocol=dict(methods=ARMS,actor_cases=PROBES,deadline=240,per_case_calls=1)
    write(root/'registration.json',dict(t=utc(),files=hashes,inputs=parent['inputs'],
             archived=archived,trigger='original GP only',cutoff_dbm=-80,objective='T+I',**protocol))


def check_field(public,spec,f,include_radial=False):
    """Post-hoc paired scoring on identical first-warning forward stencils."""
    t=f['events'][0]['now']
    points=[r for r in f['points'] if r['received']<=t]
    x,y=points[-1]['xy']
    q=np.array([[u,v] for u in np.arange(x+2,min(x+30,119.)+1e-6,2)
                      for v in np.arange(max(0.,y-20),min(100.,y+20)+1e-6,2)])
    world=RadioWorld(spec)
    bank=Bank(public,points,t)
    gp=Belief(points,t)
    if include_radial:
        radial=Footprint(public,points)
        margin=radial.level+radial.offsets(q)+80.
    results=[]
    for dt in (0.,3.):
        truth=world.truth(q,t+dt)>-80.
        m,s=gp.predict(np.c_[q,np.full(len(q),t+dt)])[:2]
        predictions={'gp':ndtr((m+80)/np.maximum(s,1e-8)),
                     'bank':bank.probability(q,dt)}
        if include_radial:
            # Match the archived display, then isolate the effect of level uncertainty.
            predictions['radial']=(margin>0.)@radial.w
            predictions['radial_sd']=ndtr(margin/bank.level_sd)@radial.w
        for name,p in predictions.items():
            hit=int(((p>=.5)&truth).sum())
            union=int(((p>=.5)|truth).sum())
            results.append(dict(t=t,horizon=dt,method=name,n=len(p),positive=int(truth.sum()),
               iou=hit/union if union else None,brier=float(np.mean((truth-p)**2))))
    return results


def verified_registration(root):
    reg=read(root/'registration.json')
    for rel,sha in reg['files'].items():
        if digest((ROOT/rel).read_bytes())!=sha or digest((root/'frozen'/rel).read_bytes())!=sha:
            raise ValueError('frozen implementation changed: '+rel)
    for rel,sha in reg['archived'].items():
        if digest((PARENT/rel).read_bytes())!=sha:
            raise ValueError('archived flight changed: '+rel)
    return reg


def run(run_id,stage):
    if not re.fullmatch('[a-zA-Z0-9_-]+',run_id):
        raise ValueError(run_id)
    root=BASE/run_id
    if stage=='prepare':
        return prepare(root)
    reg=verified_registration(root)
    if reg['methods']!=list(ARMS):
        raise ValueError('not a contours trial')
    table={}
    fields={}
    for case in CASES:
        folder=root/case
        public=read(folder/'layout.json')
        spec=read(folder/'private.json')
        if [digest(public),digest(spec)]!=reg['inputs'][case]:
            raise ValueError(case)
        methods=ARMS+(('guided',) if case in PROBES else ())
        if stage in ('render','previous'):
            from .contour_replay import render
            if stage=='previous':
                old=[p.parent for p in sorted((PARENT/case).glob('*/flight.json'))]
                render(public,spec,old,root/'previous'/case,previous=True)
            else:
                available = [folder/arm for arm in methods
                             if arm!='guided' or (folder/arm/'flight.json').is_file()]
                render(public,spec,available,folder,previous=False)
        elif stage=='audit':
            table[case]={}
            archived=read(PARENT/case/'radial/flight.json')
            table[case]['radial']=archived['metrics']
            fields[case]=check_field(public,spec,archived)
            for arm in methods:
                out=folder/arm
                table[case][arm]=audit(out,public,spec)
                record=read(out/'flight.json')
                t=record['events'][0]['now']
                assert t==archived['events'][0]['now']
                assert record['points'][:int(t)+1]==archived['points'][:int(t)+1]
                for e in record['events']:
                    assert e['chosen']==min(e['scored'],key=lambda r:r['predicted_T_I'])
                    history=[p for p in record['points'] if p['received']<=e['now']]
                    assert e['fields']==Bank(public,history,e['now']).describe(public)
        else:
            for arm in methods:
                out=folder/arm
                if (stage=='guided')!=(arm=='guided') or (out/'flight.json').exists():
                    continue
                start=time.perf_counter()
                try:
                    fly(out,public,spec,arm,planner=plan)
                except Awaiting:
                    return
                finally:
                    write(out/f'pass_{time.time_ns()}.json',dict(elapsed=time.perf_counter()-start))
    if stage=='audit':
        summary={}
        for name in ('radial',*ARMS):
            rows=[table[c][name] for c in CASES]
            summary[name]=dict(cost=np.mean([r['T_I'] for r in rows]) if all(r['arrived'] for r in rows) else None,
                    offline_s=sum(r['offline_s'] for r in rows),
                    arrived=sum(r['arrived'] for r in rows),swaps=sum(r['actual_side']!=r['initial_side'] for r in rows))
        write(root/'audit.json',dict(summary=summary,cases=table,forecasts=fields))
        print(summary)
