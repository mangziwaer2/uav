"""The shared branch operator with finite-acceleration dual-UAV pricing."""
from copy import deepcopy
from dataclasses import replace
import math
import numpy as np
from . import branch_operator as branch
from .cooperative import Trajectory
from .gp_pricing import BranchSettings, MemoizedPosterior, ResourceStop
from .path_metrics import path_length


class KinematicPricing:
    def __init__(self,model,now,position,flown,incumbent,settings,connector,horizon,scout_motion=None,prefer_nominal=False):
        self.model=MemoizedPosterior(model);self.now=now;self.position=list(position);self.flown=flown
        self.geo=connector.geo;self.connector=connector;self.cooperative_settings=settings
        self.horizon=horizon;self.scout_motion=scout_motion;self.cost_scale=5.
        self.prefer_nominal=prefer_nominal
        self.settings=BranchSettings(horizon_s=horizon,receiver_limit=1500000,score_limit=30000)
        self.calls=self.points=self.unknown_rejections=0;self.cache={}

    def query(self,xy,clocks):
        self.points+=len(clocks)
        if self.points>self.settings.receiver_limit:raise ResourceStop('kinematic branch GP budget exhausted')
        return self.model.predict(xy,clocks)

    def arrival_time(self,route,speed=5.):
        return self.now+Trajectory(route,speed,self.cooperative_settings.main_acceleration,self.now).duration

    def legal(self,route,complete=False,target=None,suffix_length=0.):
        if not route or not np.allclose(route[0],self.position,atol=1e-7,rtol=0):return False
        if complete and not np.allclose(route[-1],[110.,50.]):return False
        tail=0. if complete else (math.dist(route[-1],target)+suffix_length if target is not None else math.dist(route[-1],[110.,50.]))
        if self.flown+path_length(route)+tail>125.+1e-7:return False
        return all(self.connector.edge(a,b) for a,b in zip(route,route[1:]))

    def describe(self,route,*,complete=True,target=None,suffix_length=0.):
        self.calls+=1
        if self.calls>self.settings.score_limit:raise ResourceStop('kinematic branch score budget exhausted')
        key=(tuple(map(tuple,route)),complete,None if target is None else tuple(target),suffix_length)
        if key in self.cache:return self.cache[key]
        if not self.legal(route,complete,target,suffix_length):return dict(proxy=math.inf,reason='hard_constraints')
        s=self.cooperative_settings;length=path_length(route)
        tail=0. if complete else (math.dist(route[-1],target)+suffix_length if target is not None else math.dist(route[-1],[110.,50.]))
        alternatives=[]
        for speed in (s.main_speed,s.main_slow_speed):
            motion=Trajectory(route,speed,s.main_acceleration,self.now)
            total_time=self.now+motion.duration+tail/speed
            if total_time>s.maximum_seconds or s.initial_energy_wh-total_time*s.flight_power_w/3600.<s.reserve_energy_wh:continue
            if self.scout_motion is not None and any(
                math.dist(motion.state(t)[0],self.scout_motion.state(t)[0])<s.separation_m-1e-6
                for t in np.arange(self.now,self.now+min(s.prefix_s,motion.duration)+.001,.1)):continue
            xy,clocks,weights=motion.quadrature(self.horizon)
            mu,sd,code=self.query(xy,clocks)
            if np.any(code>=2):self.unknown_rejections+=1;continue
            power=float(weights@10.**((mu+1.281551565545*sd+80.)/10.))
            peak=float(np.max(mu+1.281551565545*sd)+70.) if len(mu) else -20.
            alternatives.append(dict(proxy=length+tail+power,length_m=length,total_length_m=self.flown+length+tail,
                travel_s=motion.duration,speed_mps=speed,common_window_s=self.horizon,
                gp_q90_power_ds=power,gp_I=power/5.,GP_power_ds_m=power,
                peak_q90_margin_db=peak,unpriced_length_m=max(0.,length-float(weights.sum())),
                unpriced_future_s=max(0.,motion.duration-self.horizon),unknown_I_used=False,
                objective='L_complete + common_frozen_window_GP_q90_power_ds',objective_unit='m'))
        if not alternatives:return dict(proxy=math.inf,reason='unknown_or_motion_constraints')
        safe=[v for v in alternatives if v['peak_q90_margin_db']<0.]
        normal=[v for v in (alternatives if self.prefer_nominal else safe) if v['speed_mps']==s.main_speed]
        result=min(normal or safe or alternatives,key=lambda v:(v['proxy'],v['travel_s']))
        self.cache[key]=result;return result


def branch_plan(model,now,position,incumbent,flown,old_motion,settings,connector,seed,scout_motion=None,proposer=None,nominal_when_not_warned=False):
    prefix,initial,first=old_motion.continuation(now)
    braking=Trajectory(prefix,max(initial,settings.main_slow_speed),settings.main_acceleration,now,initial,first)
    root=prefix[-1];root_time=braking.end_s;root_flown=flown+path_length(prefix)
    suffix=deepcopy(incumbent)
    if len(prefix)>1:
        if len(suffix)>1 and math.dist(root,suffix[1])<1e-7:suffix=suffix[1:]
        else:suffix=[root,*suffix[1:]]
    if not np.allclose(suffix[0],root):raise ValueError('incumbent does not connect to braking root')
    horizon=max(.25,settings.horizon_s-braking.duration)
    reference=Trajectory(suffix,old_motion.speed,settings.main_acceleration,root_time)
    xy,ts,_=reference.quadrature(horizon)
    bad=np.flatnonzero(model.predict(xy,ts)[2]>=2)
    if len(bad):horizon=max(0.,float(ts[bad[0]]-root_time-.125))
    if horizon<.25:raise ValueError('no common supported branch window after braking')
    price=KinematicPricing(model,root_time,root,root_flown,suffix,settings,connector,horizon,scout_motion,nominal_when_not_warned)
    prepared=branch.prepare(price,suffix)
    offered=[n['id'] for n in prepared['nodes']]
    proposal=dict(schema_valid=True,node_ids=offered,new_nodes=[],numeric=True,node_policy='all_offered')
    actor_record=None
    if proposer is not None:
        proposal,actor_record=proposer(price,prepared,suffix)
        if not proposal.get('schema_valid'):raise ValueError('LLM proposal invalid; no silent numerical replacement')
    graph_settings=branch.GraphSettings(sample_limit=settings.rrt_samples,
        max_active_per_layer=max(30,len(offered)),catalog_paths=128,
        optimize_paths=max(1,min(4,settings.rrt_samples//3)),max_seed_paths=64)
    built=branch.build_graph(price,suffix,prepared,proposal,seed=seed,settings=graph_settings,optimized=True)
    bxy,bts,bds=braking.quadrature(braking.duration)
    if len(bts):
        mu,sd,code=model.predict(bxy,bts)
        if np.any(code>=2):raise ValueError('unsupported mandatory braking prefix')
        brake_power=float(bds@10.**((mu+1.281551565545*sd+80.)/10.))
    else:brake_power=0.
    candidates=[]
    for raw in built['candidates']:
        row=deepcopy(raw);route=prefix[:-1]+row['xy']
        row.update(xy=route,proxy=row['proxy']+path_length(prefix)+brake_power,
            length_m=path_length(route),travel_s=braking.duration+row['travel_s'],
            common_window_s=braking.duration+horizon,
            gp_q90_power_ds=row['gp_q90_power_ds']+brake_power)
        candidates.append(row)
    selected=min(candidates,key=lambda c:(c['proxy'],c['travel_s'],c['id']))
    return selected,dict(candidates=candidates,searches=built['searches'],score_calls=price.calls,
        graph=built['graph'],branch_proposal=proposal,branch_resources=built['resources'],
        branch_prepared=prepared,local_repairs=built['local_repairs'],
        common_window_s=braking.duration+horizon,selection='shared_branch_operator_numeric_q90',
        branch_operator='src.uav_em.branch_operator.prepare/build_graph',
        all_public_routes_preserved=True,braking_root=root,braking_root_time_s=root_time,LLM=actor_record)
