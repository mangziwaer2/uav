"""Reproducible staged alarm planning, no simulator access in Controller."""
import json
import re
import time
import numpy as np
from .alarm_models import Discounted, Equivalent, forecasts
from .alarm_tree import menu, search, expand, continuation_options, BUDGET
from .io import ROOT, digest, read, write, utc
from .point_belief import Belief
from .point_flight import BASE, accounting, register, fly, LIMIT, NOMINAL
from .point_branches import feasible
from .point_recourse import evaluate
from .radio_world import RadioWorld

ARMS = ('commit','puct','integral','discount','guided')
EXP = dict(arms=ARMS, initial=NOMINAL, prior=None, target='T+I', cooldown=4, max_events=12,
           budget=BUDGET, max_requests=2, receipt_s=240, hypotheses='GP and radial surrogate',
           resolution_s=.05, point_hz=1, stage_delay_s=1, voi_min=.01, window_s=8)


class Awaiting(Exception):
    pass


def parse(raw, allowed):
    try:
        a = json.loads(raw)
        if set(a) != {'shape','trend','reason','choice'}:
            return None
        if any(type(a[k]) is not str or not 0 < len(a[k]) <= 500 for k in ('shape','trend','reason')):
            return None
        c = a['choice']
        if (isinstance(c,list) and len(c)==2 and c[0]!=c[1] and
            all(type(i) is type(allowed[0]) and i in allowed for i in c)):
            return a
    except (ValueError,TypeError,IndexError):
        pass
    return None


def evidence(model, points):
    now = model.now
    s = model.summary(points[-1]['xy'])
    w = list(s['hypotheses'].values())
    return dict(t=now, recent=np.round([[*p['xy'],p['dbm']] for p in points[-6:]],2).tolist(),
                gp_local_wide_X_Y=[round(sum(w[j:j+2]),3) for j in range(0,8,2)],
                delta3_sd=[s['same_place_delta_3s'],s['delta_sd']],
                radial=Equivalent(points).summary())


class Controller:
    def __init__(self,out,arm):
        self.model = Discounted if arm=='discount' else Belief
        self.out, self.arm = out,arm
        self.last, self.roots, self.deferred = -10., 0, None
        self.receipts = []

    def ask(self, packet, allowed):
        index = len(self.receipts)+1
        path = self.out/'requests'/f'D{index:03d}'
        request = path/'request.json'
        if not request.exists():
            path.mkdir(parents=True)
            write(path/'public.json',packet)
            write(request,dict(digest=digest(packet), started=time.time(), utc=utc(), fork_turns='none',
                tools='instruction only', platform='project rules and platform instructions injected',
                model=None,tokens=None,price=None,allowed=allowed))
        meta = read(request)
        if digest(packet)!=meta['digest'] or packet!=read(path/'public.json') or allowed!=meta['allowed']:
            raise ValueError('input changed on resume')
        source = path/'raw.txt'
        receipt = path/'receipt.json'
        if not receipt.exists():
            wall = time.time()-meta['started']
            if not source.exists() and wall < EXP['receipt_s']:
                print('AWAITING',path,flush=True)
                raise Awaiting
            raw = source.read_text() if source.exists() else ''
            parsed = parse(raw,allowed) if 0<=wall<=EXP['receipt_s'] else None
            write(receipt,dict(elapsed_s=wall, valid=parsed is not None, answer=parsed,
                  timeout=wall>EXP['receipt_s'], choice=parsed['choice'] if parsed else [],
                  raw_sha=digest(raw.encode()),utc=utc(),request=index))
        rec = read(receipt)
        if rec['raw_sha'] != digest(source.read_bytes() if source.exists() else b''):
            raise ValueError('answer changed')
        self.receipts.append(rec)
        return rec

    def details(self):
        return dict(llm_calls=len(self.receipts),
                    request_wall_s=sum(r['elapsed_s'] for r in self.receipts))

    def step(self, b, points, motion, flown, online, warning):
        if self.deferred:
            pending = self.deferred
            self.deferred = None
            if not online:
                return motion,dict(now=b.now,kind='offline',proposed=None,changed=False,
                         scored=[], chosen=dict(family='cached',xy=motion.suffix(b.now)))
            return self.continue_at(b,points,motion,flown,*pending)
        if (not online or not warning['alert'] or b.now-self.last < 4. or
            self.roots >= 12 or motion.end_s-b.now <= 2.):
            return motion, None
        self.last = b.now
        self.roots += 1
        assessment = evidence(b,points)
        rec = None
        if self.arm=='guided' and self.roots==1:
            allowed=['keep','early','late','up','down']
            rec=self.ask(dict(assessment, alert=np.round([*warning['xy_t'],warning['mean'],
                                warning['sd']],2).tolist(), actions=allowed),allowed)
        paths, rows, counts = menu(b,motion,flown)
        data = dict(now=b.now, kind='alarm', field=assessment, scored=rows, proposed=rec,
                    counts=counts, warning=warning)
        chosen = int(np.argmin([r['predicted_T_I'] for r in rows]))
        if self.arm in ('integral','discount'):
            analysis = evaluate(b,paths,dy=.1)
            data['voi']=analysis
            if analysis['gain_s']>=EXP['voi_min']:
                ids = analysis['preferred_prefix_ids']
                plan = next(g for g in analysis['groups'] if g['routes']==ids)
                chosen = plan['cached']
                self.deferred=(paths,rows,None,plan)
        if self.arm in ('guided','puct'):
            tree=search(b,paths,rows,rec['choice'] if rec else [],1900+self.roots)
            chosen=tree['cached']
            data['tree']=tree
            self.deferred=(paths,rows,tree,None)
        data.update(chosen=rows[chosen],route_index=chosen,changed=paths[chosen] is not motion)
        return paths[chosen],data

    def continue_at(self,b,points,motion,flown,paths,rows,tree,plan):
        assessment=evidence(b,points)
        data=dict(now=b.now,kind='observed',field=assessment,proposed=None)
        if plan:
            y=points[-1]['dbm']
            i=next((p['route'] for p in plan['online_policy']
                    if p['lower_dbm']<=y<p['upper_dbm']),plan['cached'])
            options=[(rows[i]['family'],paths[i])]
            slots=[0] if paths[i] is not motion else []
            data.update(realized_dbm=y, policy_pick=i)
        else:
            options,pilots,counts=continuation_options(b,motion,paths,rows,tree,flown)
            slots=sorted(range(len(pilots)),key=lambda i:pilots[i]['approx'])[:2]
            data.update(pilots=pilots,counts=counts,numeric_slots=slots)
            if self.arm=='guided' and self.roots==1 and len(pilots)>2:
                packet=dict(assessment, current=np.round(motion.suffix(b.now),2).tolist(),
                            actions=[[p['id'],p['action'],*p['turn'],p['seconds'],p['approx']]
                                     for p in pilots])
                rec=self.ask(packet,list(range(len(pilots))))
                data['proposed']=rec
                slots=rec['choice']
        new,checked,j=expand(b,motion,flown,options,slots)
        data.update(chosen=checked[j],scored=checked,slots=slots,changed=new is not motion)
        return new,data


def audit(folder, spec, arms=ARMS):
    world = RadioWorld(spec)
    reports, traces = {}, {}
    for arm in arms:
        f = read(folder/arm/'flight.json')
        assert f['metrics']==accounting(f)
        series = f['points']
        for i,p in enumerate(series):
            assert p['received']==p['t']==i
            assert f['fits'][i]['used']==i+1
            assert f['fits'][i]['history_hash']==digest(series[:i+1])
            err = np.random.default_rng(np.random.SeedSequence([spec['seed'],i,905])).normal()
            assert world.truth(p['xy'],i)+err == p['dbm']
        events = {r['now']:r for r in f['events']}
        motion = feasible(NOMINAL,0.,0.)
        length=0.
        prev=NOMINAL[0]
        for r in f['executed']:
            xy,t=r['xy'],r['t']
            length+=np.linalg.norm(np.asarray(xy)-prev)
            prev=xy
            pos,v,_=motion.state(t)
            assert np.linalg.norm(np.array(pos)-xy)<1e-6 and abs(v-r['speed'])<1e-6
            assert world.truth(xy,t)==r['truth_dbm'] and r['online']==(r['truth_dbm']<=LIMIT)
            if t not in events:
                continue
            e=events[t]
            assert r['online'] or (e['kind']=='offline' and not e['changed'])
            if 'tree' in e:
                assert len(e['tree']['simulations'])==sum(e['tree']['visits'])==BUDGET
            if e['changed']:
                before=motion
                motion=feasible(e['chosen']['xy'],t,length,v)
                assert motion
                if v>1e-5:
                    assert np.linalg.norm(np.array(before.state(t+1e-5)[0])-motion.state(t+1e-5)[0])<1e-7
        key=digest(series)
        if key not in traces:
            traces[key]=forecasts(series)
        reports[arm]=dict(metrics=f['metrics'],track=key,requests=f['llm_calls'],
              request_wall_s=f['request_wall_s'],final_pass_s=f['wall_s'],
              changes=[e['now'] for e in events.values() if e['changed']],
              full_prices=sum(len(e['scored']) for e in events.values()))
    errors={}
    for key, log in traces.items():
        errors[key]={h:{m:float(np.mean([abs(v['prediction'][m]-v['target'])
                  for v in log if v['horizon']==h])) for m in log[0]['prediction']} for h in (1,3,6)}
    write(folder/'analysis.json',dict(arms=reports,mae=errors,forecasts=traces))
    print('verified',len(reports),'tracks',len(traces))


def run(run_id,stage):
    if not re.fullmatch('[a-zA-Z0-9_-]+',run_id):
        raise ValueError('invalid trial name')
    root=BASE/run_id
    if stage=='prepare':
        return register(root,EXP)
    meta=read(root/'registration.json')
    for path,h in meta['sha256'].items():
        if digest((ROOT/path).read_bytes())!=h or digest((root/'frozen'/path).read_bytes())!=h:
            raise ValueError('registered input changed '+path)
    spec=read(root/'frozen/outputs/unknown_environment/private_scenario.json')
    if stage=='render':
        from .point_replay import render
        return render(root,spec,ARMS)
    if stage=='audit':
        return audit(root,spec)
    for arm in ARMS if stage=='numeric' else ('guided',):
        folder=root/arm
        if (arm=='guided')!=(stage=='guided') or (folder/'flight.json').exists():
            continue
        began=time.perf_counter()
        try:
            fly(root,arm,spec,Controller(folder,arm))
        except Awaiting:
            print('resume guided after raw.txt')
        finally:
            write(folder/f'pass_{time.time_ns()}.json',dict(elapsed=time.perf_counter()-began,utc=utc()))
