"""Common frozen GP price window; unknown rejects pricing."""
from copy import deepcopy
from dataclasses import dataclass
import json,math,time
import numpy as np
from .fan import FanSettings,plan as simple_plan,fan_points
from .mission import geometry,fit
from .path_metrics import path_length
from .rrt import search
@dataclass(frozen=True)
class BranchSettings:
    horizon_s: float=6.
    quadrature_s: float=.25
    searches: int=6
    samples_each: int=64
    receiver_limit: int=500000
    score_limit: int=20000
    local_trials: int=32
    targets: int=6


class ResourceStop(RuntimeError):pass


def receivers(route,now,*,horizon=None,step=.25):
    points=[];times=[];weights=[];elapsed=0.
    for a,b in zip(route,route[1:]):
        duration=math.dist(a,b)/5.
        use=duration if horizon is None else min(duration,max(0.,horizon-elapsed))
        if use>1e-10:
            count=math.ceil(use/step);offsets=(np.arange(count)+.5)*use/count
            points.extend(np.asarray(a)+offsets[:,None]/duration*(np.asarray(b)-a))
            times.extend(now+elapsed+offsets);weights.extend([use/count]*count)
        elapsed+=duration
        if horizon is not None and elapsed>=horizon-1e-9:break
    return np.asarray(points,float).reshape(-1,2),np.asarray(times,float),np.asarray(weights,float)


def at_distance(route,distance):
    for i,(a,b) in enumerate(zip(route,route[1:])):
        length=math.dist(a,b)
        if distance<length-1e-9:return [*(np.asarray(a)+distance/length*(np.asarray(b)-a)).tolist(),i]
        distance-=length
    return [*route[-1],len(route)-2]


class GPPricing:
    def __init__(self,history,now,position,flown,incumbent,*,settings=BranchSettings(),deadline=None,posterior=None,objective='distance_power'):
        if objective not in ('distance_power','time_power'):raise ValueError('explicit objective required')
        self.objective=objective;self.cost_scale=5. if objective=='distance_power' else 1.
        self.settings=settings;self.now=now;self.position=list(position);self.flown=flown
        self.geo=geometry();self.model=posterior or fit(history,now);self.deadline=deadline
        self.calls=0;self.points=0;self.cache={};self.unknown_rejections=0;self.edge_cache={}
        xy,t,w=receivers(incumbent,now,horizon=settings.horizon_s,step=settings.quadrature_s)
        _,_,codes=self.query(xy,t);bad=np.flatnonzero(codes>=2)
        # Whole identical clock interval, ending before the first unknown cell.
        self.horizon=float(w[:bad[0]].sum()) if len(bad) else float(w.sum())
        self.horizon=min(self.horizon,math.dist(position,[110.,50.])/5.)
        if self.horizon<.25-1e-8:raise ValueError('no comparable GP window; no unknown-I substitution')
    def budget(self):
        if self.deadline is not None and time.perf_counter()>self.deadline:raise ResourceStop('GP branch path_metrics wall exhausted')
    def query(self,xy,t):
        self.budget()
        if self.points+len(t)>self.settings.receiver_limit:raise ResourceStop('GP receiver resource exhausted')
        self.points+=len(t);return self.model.predict(xy,t)
    def legal(self,route,complete=False,target=None,suffix_length=0.):
        if not route or not np.allclose(route[0],self.position,atol=1e-8,rtol=0):return False
        if complete and not np.allclose(route[-1],[110.,50.],atol=1e-8,rtol=0):return False
        length=path_length(route)
        bound=length if complete else length+(math.dist(route[-1],target)+suffix_length if target is not None else math.dist(route[-1],[110.,50.]))
        total_time=self.now+bound/5.
        if self.flown+bound>125.+1e-8 or total_time>90. or 100.-total_time*350./3600.<15.:return False
        if not all(self.geo.free(p) for p in route):return False
        for a,b in zip(route,route[1:]):
            key=tuple(sorted((tuple(a),tuple(b))))
            if key not in self.edge_cache:self.edge_cache[key]=self.geo.edge_free(a,b)
            if not self.edge_cache[key]:return False
        return True
    def describe(self,route,*,complete=True,target=None,suffix_length=0.):
        self.budget();self.calls+=1
        if self.calls>self.settings.score_limit:raise ResourceStop('GP route score resource exhausted')
        key=(tuple(map(tuple,route)),complete,tuple(target) if target is not None else None,suffix_length)
        if key in self.cache:return self.cache[key]
        if not self.legal(route,complete,target,suffix_length):return dict(proxy=math.inf,reason='hard_constraints')
        duration=path_length(route)/5.;h=min(duration,self.horizon)
        xy,t,w=receivers(route,self.now,horizon=h,step=self.settings.quadrature_s)
        if len(t):
            mean,_,code=self.query(xy,t)
            if np.any(code>=2):
                self.unknown_rejections+=1
                return dict(proxy=math.inf,reason='unknown_inside_common_window',compared_s=self.horizon)
            exposure=float(w@10.**((mean+80.)/10.))
        else:exposure=0.
        result=dict(proxy=self.cost_scale*(duration+exposure),travel_s=duration,length_m=duration*5.,total_length_m=self.flown+duration*5.,
            gp_I=exposure,compared_s=h,common_window_s=self.horizon,unpriced_future_s=max(0.,duration-h),
            GP_power_ds_m=5.*exposure,objective_unit='m' if self.cost_scale==5. else 's',
            unknown_I_used=False,objective='L_complete + normalized_power_integral_ds_GP_window' if self.cost_scale==5. else 'T_complete + I_GP_same_frozen_window')
        self.cache[key]=result;return result
    def score(self,route):return self.describe(route)['proxy']


def simple_candidates(price,incumbent,extra=()):
    result=simple_plan(incumbent,geometry=price.geo,speed_mps=5.,original_start=[10.,50.],now=price.now,flown_m=price.flown,
        energy_left_wh=100.-price.now*350./3600.,reserve_wh=15.,flight_power_w=350.,maximum_time_s=90.,
        additional_waypoints=extra,settings=FanSettings(complete_route_limit=64),score_route=None)
    return result

class MemoizedPosterior:
    def __init__(self,model):
        self.model=model;self.now=model.now;self.cache={};self.requested=0;self.evaluated=0;self.hits=0
    def predict(self,xy,times):
        xy=np.asarray(xy,float);times=np.asarray(times,float)
        if xy.shape!=(len(times),2) or times.ndim!=1 or not np.isfinite(xy).all() or not np.isfinite(times).all() or (times<self.now).any():
            raise ValueError('finite current/future receiver vectors required')
        self.requested+=len(times)
        keys=[(float(p[0]),float(p[1]),float(t)) for p,t in zip(xy,times)]
        missing=list(dict.fromkeys(key for key in keys if key not in self.cache))
        if missing:
            values=np.asarray(missing);mu,sd,code=self.model.predict(values[:,:2],values[:,2]);self.evaluated+=len(missing)
            for key,m,s,c in zip(missing,mu,sd,code):self.cache[key]=(float(m),float(s),int(c))
        self.hits+=len(keys)-len(missing)
        values=np.asarray([self.cache[key] for key in keys],float).reshape(-1,3)
        return values[:,0],values[:,1],values[:,2].astype('uint8')


class CachedGPPricing(GPPricing):
    def __init__(self,history,now,position,flown,incumbent,**kwargs):
        posterior=kwargs.pop('posterior',None)
        wrapped=MemoizedPosterior(posterior if posterior is not None else fit(history,now))
        super().__init__(history,now,position,flown,incumbent,posterior=wrapped,**kwargs)

class MemoizedGeometry:
    def __init__(self,geometry):
        self.geometry=geometry;self.free_cache={};self.edge_cache={}
        self.statistics=dict(free_requests=0,free_actual=0,edge_requests=0,edge_actual=0)
    def __getattr__(self,name):return getattr(self.geometry,name)
    def free(self,p):
        self.statistics['free_requests']+=1;key=tuple(map(float,p))
        if key not in self.free_cache:
            self.statistics['free_actual']+=1;self.free_cache[key]=self.geometry.free(p)
        return self.free_cache[key]
    def edge_free(self,a,b):
        self.statistics['edge_requests']+=1;key=(tuple(map(float,a)),tuple(map(float,b)))
        if key not in self.edge_cache:
            self.statistics['edge_actual']+=1;self.edge_cache[key]=self.geometry.edge_free(a,b)
        return self.edge_cache[key]


class FastGPPricing(CachedGPPricing):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.geo=MemoizedGeometry(self.geo)
