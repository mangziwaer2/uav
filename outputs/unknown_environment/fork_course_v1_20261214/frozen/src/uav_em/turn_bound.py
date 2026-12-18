"""Accessible turning distances and nonnegative GP quadrature bounds."""
import math

import numpy as np

from .alarm_trial import Controller, evidence, parse
from .io import digest, read, write
from .point_branches import GOAL, feasible, library


def actions(motion, now, flown):
    # Retain the former menu. Expand the reachable forward ray to the physical
    # boundary. Braking distance is a lower bound, not a forced turn.
    old, counts = library(motion, now, flown)
    pool = [('keep',motion)]
    for family, options in old.items():
        options.sort(key=lambda m:m.end_s)
        n = 7 if family == 'coast' else 2
        for i in np.unique(np.linspace(0,len(options)-1,min(n,len(options)),dtype=int)):
            label = ('early' if i < len(options)/2 else 'late') if family=='coast' else family.split('_')[0]
            pool.append((label,options[i]))
    points, speed, _ = motion.continuation(now)
    if speed>1e-6:
        delta = np.array(points[-1])-points[0]
        axis = delta/np.linalg.norm(delta)
        d = 0.
        while d+np.linalg.norm(delta)+flown <= 125.+1e-8:
            turn = (points[-1]+d*axis).tolist()
            if not (0<=turn[0]<=120. and 0<=turn[1]<=100.):
                break
            counts['tried'] += 1
            trial = feasible([points[0],turn,GOAL],now,flown,speed)
            if trial is None:
                counts['rejected'] += 1
            else:
                pool.append(('early' if d<12 else 'late',trial))
            d += 2.
    seen = set()
    unique = []
    for label,m in pool:
        key = tuple(map(tuple,m.suffix(now)))
        if key not in seen:
            seen.add(key)
            unique.append((label,m))
    return unique, counts


def prepare_rows(options, now):
    pending=[]
    for label,m in options:
        times=np.unique(np.r_[np.arange(now,m.end_s,.25),min(now+8.,m.end_s),m.end_s])
        queries=[(*m.state(t)[0],float(t)) for t in (times[1:]+times[:-1])/2]
        pending.append(dict(family=label,xy=m.suffix(now),time=m.end_s-now,
                            queries=queries,dt=np.diff(times),window=times[1:]<=now+8.))
    return pending


def order_actions(rows, advice):
    def rank(i):
        family=rows[i]['family']
        slot=advice.index(family) if family in advice else len(advice)
        return slot,rows[i]['time'],i
    return sorted(range(len(rows)),key=rank)


def solve(model, options, bounded=False, shared=False, advice=()):
    """Positive terms form a lower bound for the frozen discretized cost."""
    pool=prepare_rows(options,model.now)
    order=order_actions(pool,advice)
    best=(math.inf,0)
    cache={}
    priced=[]
    proof=[]
    possible=sum(len(r['queries']) for r in pool)
    calls=used=seen=0
    for i in order:
        row=pool[i]
        q=row['queries']
        n=len(q)
        values=[]
        # Evaluate the common 8 s window first, followed by 2 s blocks.
        stop=0
        cuts=range(32,n+8,8) if bounded and n>32 else [n]
        bound=row['time']
        for edge in cuts:
            if bounded and bound>best[0]+1e-9:
                break
            segment=q[stop:min(n,edge)]
            missing=[p for p in segment if not shared or p not in cache]
            if missing:
                power=model.predict(missing)[2]
                calls+=1
                used+=len(missing)
                cache.update(zip(missing,power))
            values.extend(cache[p] for p in segment)
            seen+=len(segment)
            stop+=len(segment)
            bound=row['time']+float(row['dt'][:stop]@values)
        assert stop<=n
        if stop<n:
            proof.append(dict(id=i,lower=bound,upper=best[0],processed=stop,total=n,
                              family=row['family'],xy=row['xy']))
        else:
            win=row['window']
            values=np.asarray(values)
            priced.append(dict(id=i,xy=row['xy'],family=row['family'],time=row['time'],
                               window_I=float(row['dt'][win]@values[win]),
                               tail_I=float(row['dt'][~win]@values[~win]),predicted_T_I=bound))
            # Always break numerical ties by the original enumeration index.
            if bound<best[0]-1e-9 or (abs(bound-best[0])<=1e-9 and i<best[1]):
                best=(bound,i)
    chosen=next(r for r in priced if r['id']==best[1])
    return options[best[1]][1],dict(scored=priced,chosen=chosen,pruned=proof,order=order,
            resources=dict(possible=possible,receivers=used,batches=calls,
                           skipped=possible-seen,reuse=seen-used))


class RayController(Controller):
    def step(self,b,points,motion,flown,online,warning):
        if (not online or not warning['alert'] or b.now-self.last<4. or self.roots>=12
                or motion.end_s-b.now<=2.):
            return motion,None
        self.last=b.now
        self.roots+=1
        rec=None
        if self.arm=='hint' and self.roots==1:
            allowed=['keep','early','late','up','down']
            packet=dict(evidence(b,points),alert=np.round([*warning['xy_t'],warning['mean'],
                        warning['sd']],2).tolist(),actions=allowed)
            rec=self.ask(packet,allowed)
        options,counts=actions(motion,b.now,flown)
        picked,event=solve(b,options,bounded=self.arm in ('bound','hint'),
                           shared=self.arm!='dense',advice=rec['choice'] if rec else [])
        event.update(now=b.now,kind='ray',warning=warning,counts=counts,
                     proposed=rec,changed=picked is not motion)
        return picked,event


    def ask(self, packet, allowed):
        folder=self.out.parent/'frozen/advice'
        original=read(folder/'public.json')
        if digest(original)!=digest(packet):
            raise ValueError('first warning differs from saved packet')
        answer=parse((folder/'raw.txt').read_text(),allowed)
        if answer is None:
            raise ValueError('invalid proposal in archived call')
        return dict(choice=answer['choice'],valid=True,origin='saved proposal, no new call',
                    packet_hash=digest(packet))


def run(run_id,stage):
    import re
    from .alarm_trial import audit
    from .point_flight import register, fly, BASE, ROOT, NOMINAL
    from .point_replay import render
    if not re.fullmatch('[A-Za-z0-9_-]+',run_id):
        raise ValueError(run_id)
    folder=BASE/run_id
    arms=['dense','reuse','bound','hint']
    if stage=='prepare':
        source=BASE/'alarm_tree_v1_20261214/guided/requests/D001'
        files={name:(source/name).read_bytes() for name in ('public.json','raw.txt','receipt.json')}
        register(folder,dict(arms=arms,initial=NOMINAL,step=2.,target='T+I',prior=None,
                             guidance='hash-matched D001 replay only',
                             hashes={k:digest(v) for k,v in files.items()}))
        saved=folder/'frozen/advice'
        saved.mkdir()
        for name,data in files.items():
            with (saved/name).open('xb') as stream:
                stream.write(data)
        return
    reg=read(folder/'registration.json')
    for path,h in reg['sha256'].items():
        if digest((ROOT/path).read_bytes())!=h or digest((folder/'frozen'/path).read_bytes())!=h:
            raise ValueError(path)
    for path,h in reg['hashes'].items():
        if digest((folder/'frozen/advice'/path).read_bytes())!=h:
            raise ValueError(path)
    spec=read(folder/'frozen/outputs/unknown_environment/private_scenario.json')
    if stage=='render':
        return render(folder,spec,arms)
    if stage=='audit':
        reference=read(folder/'dense/flight.json')
        report={}
        for arm in arms:
            f=read(folder/arm/'flight.json')
            assert f['executed']==reference['executed'] and len(f['events'])==len(reference['events'])
            totals={key:0 for key in f['events'][0]['resources']}
            for e,ref in zip(f['events'],reference['events']):
                truth={x['id']:x for x in ref['scored']}
                assert e['chosen']['id']==ref['chosen']['id']
                assert len(e['scored'])+len(e['pruned'])==len(truth)
                for x in e['pruned']:
                    assert truth[x['id']]['xy']==x['xy']
                    assert truth[x['id']]['predicted_T_I']+1e-8>=x['lower']>x['upper']
                for x in e['scored']:
                    assert abs(x['predicted_T_I']-truth[x['id']]['predicted_T_I'])<1e-8
                for k,v in e['resources'].items():
                    totals[k]+=v
            assert totals['possible']==sum(totals[k] for k in ('skipped','reuse','receivers'))
            report[arm]=totals
        audit(folder,spec,arms)
        write(folder/'cost_audit.json',report)
        print(report)
        return
    for arm in arms:
        if not (folder/arm/'flight.json').exists():
            fly(folder,arm,spec,RayController(folder/arm,arm))
