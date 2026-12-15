"""Public-geometry branches. No simulator import and no case identity."""
import numpy as np
from scipy.special import softmax

from .alarm_tree import search
from .cooperative import Trajectory
from .fork_course import side, GOAL
from .path_metrics import path_length
from .point_branches import score


def route_ok(geo, path, now, length, speed):
    if path[-1]!=GOAL or length+path_length(path)>125.+1e-8:
        return None
    if not all(geo.edge_free(a,b) for a,b in zip(path,path[1:])):
        return None
    try:
        motion=Trajectory(path,5.,3.,now,speed)
    except ValueError:
        return None
    if motion.end_s<=90. and 100.-motion.end_s*350./3600.>=15.:
        return motion


def expand(public, geo, current, t, length):
    prefix, v, _=current.continuation(t)
    options=[('hold',current)]
    old=current.suffix(t)
    seen={tuple(map(tuple,old))}
    invalid=[]
    a,b,c,d=public['center']
    stops=[prefix]
    if v>1e-6:
        heading=np.subtract(prefix[-1],prefix[0])
        heading/=np.linalg.norm(heading)
        for advance in (5.,10.):
            turn=(prefix[-1]+advance*heading).tolist()
            stops.append([prefix[0],turn])
    # Before reaching the fork, one can still follow the approach to its first bend.
    if old[0][0]<public['initial'][1][0] and len(old)>2:
        stops.append(old[:2])
    for s in stops:
        x=s[-1][0]
        for direction,y0,sign in [('north',d+2.,1.),('south',b-2.,-1.)]:
            for gap in (0., 4., 8.):
                y=y0+sign*gap
                gates=[[xx,y] for xx in (a-2.,c+2.) if xx>x+1e-6]
                for via in (gates,gates[:1],[]):
                    if x>=GOAL[0]:
                        continue
                    path=s+via+[GOAL]
                    key=tuple(map(tuple,path))
                    if key in seen:
                        continue
                    seen.add(key)
                    m=route_ok(geo,path,t,length,v)
                    if m is None:
                        invalid.append(path)
                        continue
                    options.append(('turn' if len(s)==1 or s==prefix else 'extend',m))
    return options,invalid


class Footprint:
    """Soft likelihood over hypothetical roof positions, with no known transmitter."""
    def __init__(self, public, points):
        self.centers=np.array([[x,y] for a,b,c,d in public['walls']
                               for x in np.linspace(a+1,c-1,3) for y in np.linspace(b+1,d-1,3)])
        self.calls=0
        offsets=self.offsets(np.array([r['xy'] for r in points]))
        z=np.array([r['dbm'] for r in points])[:,None]-offsets
        age=points[-1]['t']-np.array([r['t'] for r in points])
        w=np.exp(-age/6.)
        # Weak nuisance-level prior. Local constancy is a forecasting assumption.
        self.level=(w@z-55.*.25)/(w.sum()+.25)
        sse=w@((z-self.level)**2)+.25*(self.level+55.)**2
        self.w=softmax(-sse/(2*2.5**2))

    def offsets(self, xy):
        r2=np.sum((xy[:,None,:]-self.centers[None,:,:])**2,axis=2)
        return -10*np.log10(r2+4.**2)

    def exposure(self, xy):
        self.calls+=len(xy)
        return 10**((self.level+self.offsets(xy)+80.)/10.) @ self.w


def price(belief, m, name, public, footprint=None):
    t=belief.now
    r=score(belief,m,t,name)
    r['channel']=side(r['xy'],public)
    if footprint is not None:
        grid=np.unique(np.r_[np.arange(t,m.end_s,.25),min(m.end_s,t+8.),m.end_s])
        q=np.array([m.state(s)[0] for s in (grid[:-1]+grid[1:])/2])
        power=footprint.exposure(q)
        r['gp_only']=r['predicted_T_I']
        r['footprint_I']=float(np.diff(grid)@power)
        r['predicted_T_I']=.5*(r['gp_only']+r['time']+r['footprint_I'])
    return r


def decide(public,geo,arm,belief,points,motion,length,warn,events,actor=None):
    t=belief.now
    options,rejected=expand(public,geo,motion,t,length)
    estimate=Footprint(public,points) if arm=='radial' else None
    rows=[price(belief,m,a,public,estimate) for a,m in options]
    for i,r in enumerate(rows):
        r['id']=i
    paths=[m for a,m in options]
    previous=events[-1] if events else None
    e=dict(now=t, parent=previous['node'] if previous else None,node=len(events),
           parent_choice=previous['chosen']['id'] if previous else None,
           t_received=points[-1]['received'],dbm=points[-1]['dbm'],xy=points[-1]['xy'],
           warning=warn,scored=rows,rejected=rejected,proposed=None)
    if estimate:
        e.update(footprint_weights=estimate.w.tolist(),extra_receivers=estimate.calls)
    best=int(np.argmin([r['predicted_T_I'] for r in rows]))
    if arm=='divert':
        opposite=[i for i,r in enumerate(rows) if r['channel']!=rows[0]['channel']]
        if opposite:
            best=min(opposite,key=lambda i:rows[i]['predicted_T_I'])
    if arm in ('tree','guided') and len(paths)>1:
        # Priors act on route families, including the currently stored route.
        labeled=[dict(r,family='hold' if i==0 else r['channel']) for i,r in enumerate(rows)]
        order=[]
        if actor and len(actor.receipts)<2 and len({r['family'] for r in labeled})>=2:
            allowed=sorted(set(r['family'] for r in labeled))
            summary=belief.summary(points[-1]['xy'])
            w=list(summary['hypotheses'].values())
            packet=dict(t=t, alert=bool(warn['alert']), goal=GOAL, block=public['center'],
                        observed=np.round([[*p['xy'],p['dbm']] for p in points[-6:]],2).tolist(),
                        gp=[round(sum(w[i:i+2]),3) for i in range(0,8,2)],
                        same_position_3s=[summary['same_place_delta_3s'],summary['delta_sd']],
                        options=[[a,round(min(r['time'] for r in labeled if r['family']==a),2)]
                                 for a in allowed],stored=rows[0]['channel'])
            e['proposed']=actor.ask(packet,allowed)
            order=e['proposed']['choice']
        tree=search(belief,paths,labeled,order,seed=3200+int(t))
        e['tree']=tree
        best=tree['cached']
    e.update(chosen=rows[best],changed=best!=0,
             switch=rows[0]['channel']!=rows[best]['channel'] and rows[best]['channel']!='past')
    return paths[best],e
