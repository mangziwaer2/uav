"""Staged point-only fork benchmark, with independent scoring and replay."""
import math
import re
import time

import numpy as np

from .alarm_trial import Controller, Awaiting
from .fork_course import CASES, GOAL, create_case, geometry, side
from .fork_planner import decide, route_ok
from .io import ROOT, read, write, digest, utc
from .point_belief import Belief
from .point_flight import BASE, LIMIT, accounting
from .radio_world import RadioWorld

ARMS = ('fixed','divert','once','rolling','radial','tree')
GUIDED = 'A_front'


def prepare(root):
    root.mkdir()
    frozen = {}
    for src in [ROOT/'run.py', ROOT/'AGENTS.md', ROOT/'docs/fork_course.md',
                *sorted((ROOT/'src/uav_em').glob('*.py'))]:
        rel = src.relative_to(ROOT)
        dest = root/'frozen'/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        data=src.read_bytes()
        with dest.open('xb') as stream:
            stream.write(data)
        frozen[str(rel)]=digest(data)
    inputs={}
    for case in CASES:
        public,private=create_case(case)
        write(root/case/'layout.json',public)
        write(root/case/'private.json',private)
        inputs[case]=[digest(public),digest(private)]
    write(root/'registration.json',dict(utc=utc(),frozen=frozen,inputs=inputs,methods=ARMS,
             guided=GUIDED, ranking='all arrivals, mean paired T+I, total outage, calculation wall',
             prior=None, period_s=1., onset_samples=5, limit_nodes=12, search_budget=96,
             actor_timeout_s=240, actor_requests=2, objective='T+I'))


def fly(folder, public, spec, arm, planner=decide, *, controller=None):
    folder.mkdir(exist_ok=arm=='guided')
    clock=time.perf_counter()
    world=RadioWorld(spec)
    geo=geometry(public)
    motion=route_ok(geo,public['initial'],0.,0.,0.)
    if not motion:
        raise ValueError('invalid initial route')
    actor=Controller(folder,arm) if arm=='guided' else None
    length=0.
    track,points,events,log=[],[],[],[]
    mid=(public['center'][0]+public['center'][2])/2
    for step in range(1801):
        t=min(step/20.,motion.end_s)
        xy,v,_=motion.state(t)
        truth=world.truth(xy,t)
        online=truth<=LIMIT
        if track:
            length+=math.dist(track[-1]['xy'],xy)
        track.append(dict(t=t,xy=xy,speed=v,truth_dbm=truth,online=online))
        if xy==GOAL or length>125.0000001 or t>=90.:
            break
        if step%20:
            continue
        noise=np.random.default_rng(np.random.SeedSequence([spec['seed'],step//20,905])).normal()
        points.append(dict(t=t,received=t,xy=xy,dbm=truth+noise))
        model=Belief(points,t)
        warn=model.warning(motion)
        if controller is not None:
            motion=controller.step(public,geo,model,points,motion,length,warn,events,online)
        elif (arm!='fixed' and online and len(points)>=5 and xy[0]<mid and
            len(events)<12 and (warn['alert'] if not events else arm not in ('divert','once'))):
            motion,node=planner(public,geo,arm,model,points,motion,length,warn,events,actor)
            events.append(node)
        log.append(dict(t=t,used=len(points),checksum=digest(points),warn=warn,
                        gp_queries=model.calls,online=online))
    data=dict(arm=arm,executed=track,points=points,events=events,fits=log,
              wall_s=time.perf_counter()-clock,initial=public['initial'])
    if actor:
        data.update(actor.details())
    if controller is not None:
        data.update(controller.details())
    metrics=accounting(data)
    metrics.update(initial_side=side(public['initial'],public),
                   actual_side=side([r['xy'] for r in track],public),
                   switches=sum(e['switch'] for e in events),nodes=len(events),
                   first=events[0]['now'] if events else None,
                   peak_dbm=max(r['truth_dbm'] for r in track))
    data['metrics']=metrics
    write(folder/'flight.json',data)
    print(folder.parent.name,arm,round(metrics['T_I'],3) if metrics['arrived'] else 'failed',
          metrics['actual_side'],metrics['nodes'],metrics['offline_s'],flush=True)


def audit(folder, public, spec):
    data=read(folder/'flight.json')
    world=RadioWorld(spec)
    geo=geometry(public)
    for key,value in accounting(data).items():
        assert data['metrics'][key]==value
    events={e['now']:e for e in data['events']}
    motion=route_ok(geo,public['initial'],0.,0.,0.)
    length=0.
    prev=public['initial'][0]
    history=[]
    for r in data['executed']:
        t=r['t']
        xy,v,_=motion.state(t)
        assert math.dist(xy,r['xy'])<1e-7 and abs(v-r['speed'])<1e-7
        assert r['truth_dbm']==world.truth(r['xy'],t) and r['online']==(r['truth_dbm']<=LIMIT)
        length+=math.dist(prev,r['xy'])
        prev=r['xy']
        if t.is_integer() and r['xy']!=GOAL and t<90.:
            j=int(t)
            point=data['points'][j]
            history.append(point)
            noise=np.random.default_rng(np.random.SeedSequence([spec['seed'],j,905])).normal()
            assert point['xy']==r['xy'] and point['dbm']==r['truth_dbm']+noise
            assert point['received']==point['t']==t
            assert digest(history)==data['fits'][j]['checksum']
            assert data['fits'][j]['used']==len(history)
        if t not in events:
            continue
        node=events[t]
        assert node['t_received']==t and node['dbm']==history[-1]['dbm'] and r['online']
        if node['node']==0:
            if 'delay_s' in data:
                assert data['requests'][0]['warning']['alert']
            else:
                assert node['warning']['alert']
        else:
            parent=data['events'][node['node']-1]
            assert node['parent']==parent['node'] and node['parent_choice']==parent['chosen']['id']
            assert t>parent['now']
        assert node['scored'][node['chosen']['id']]==node['chosen']
        if 'tree' in node:
            assert sum(node['tree']['visits'])==len(node['tree']['simulations'])==96
        for route in node['scored']:
            assert math.dist(route['xy'][0],xy)<1e-7
            alt=route_ok(geo,route['xy'],t,length,v)
            assert alt and abs(alt.end_s-t-route['time'])<1e-6
            if v>1e-5:
                assert math.dist(alt.state(t+1e-5)[0],motion.state(t+1e-5)[0])<1e-7
        if node['changed']:
            motion=route_ok(geo,node['chosen']['xy'],t,length,v)
    assert side([r['xy'] for r in data['executed']],public)==data['metrics']['actual_side']
    return dict(data['metrics'],wall_s=data['wall_s'],requests=data.get('request_wall_s',0.))


def rank(table):
    output=[]
    for arm in ARMS:
        rows=[table[c][arm] for c in CASES]
        avg=lambda key:float(np.mean([m[key] for m in rows]))
        output.append(dict(arm=arm,arrived=sum(m['arrived'] for m in rows),
                   cost=avg('T_I') if all(m['arrived'] for m in rows) else None,
                   outage=sum(m['offline_s'] for m in rows),wall=avg('wall_s'),
                   swapped=sum(m['initial_side']!=m['actual_side'] for m in rows)))
    return sorted(output,key=lambda m:(-m['arrived'],m['cost'] or math.inf,m['outage'],m['wall']))


def run(run_id,stage):
    if not re.fullmatch('[A-Za-z0-9_-]+',run_id):
        raise ValueError(run_id)
    root=BASE/run_id
    if stage=='prepare':
        return prepare(root)
    meta=read(root/'registration.json')
    for rel,h in meta['frozen'].items():
        if digest((ROOT/rel).read_bytes())!=h or digest((root/'frozen'/rel).read_bytes())!=h:
            raise ValueError('registered implementation changed '+rel)
    table={}
    for case in CASES:
        folder=root/case
        public=read(folder/'layout.json')
        spec=read(folder/'private.json')
        if meta['inputs'][case]!=[digest(public),digest(spec)]:
            raise ValueError('input changed')
        methods=ARMS+(('guided',) if case==GUIDED else ())
        if stage=='render':
            from .fork_replay import render
            render(folder,public,spec,methods)
        elif stage=='audit':
            table[case]={arm:audit(folder/arm,public,spec) for arm in methods}
        else:
            for arm in methods:
                out=folder/arm
                if (stage=='guided')!=(arm=='guided') or (out/'flight.json').exists():
                    continue
                before=time.perf_counter()
                try:
                    fly(out,public,spec,arm)
                except Awaiting:
                    return
                finally:
                    write(out/f'pass_{time.time_ns()}.json',dict(wall=time.perf_counter()-before))
    if stage=='audit':
        result=rank(table)
        write(root/'audit.json',dict(cases=table,ranking=result))
        print(result)
