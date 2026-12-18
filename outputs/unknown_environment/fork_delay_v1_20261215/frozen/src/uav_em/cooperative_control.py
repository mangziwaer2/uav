"""Public lead coordination and immediate scout risk withdrawal."""
from copy import deepcopy
import math
import numpy as np
from .cooperative import Trajectory, joined
from .path_metrics import path_length


def route_progress(point,route):
    """Signed route arc, not global x. End tangents permit lead beyond goal."""
    point=np.asarray(point,float);best=None;arc=0.
    segments=[(np.asarray(a,float),np.asarray(b,float)) for a,b in zip(route,route[1:]) if math.dist(a,b)>1e-8]
    if not segments:return 0.,math.dist(point,route[0])
    for i,(a,b) in enumerate(segments):
        delta=b-a;length=float(np.linalg.norm(delta));raw=float((point-a)@delta/(length*length))
        fraction=float(np.clip(raw,0.,1.))
        if i==0 and raw<0:fraction=raw
        if i==len(segments)-1 and raw>1:fraction=raw
        projection=a+fraction*delta;distance=float(np.linalg.norm(point-projection))
        value=(distance,arc+fraction*length)
        if best is None or value[0]<best[0]-1e-9:best=value
        arc+=length
    return best[1],best[0]


def braking_motion(motion,now,acceleration):
    prefix,speed,limit=motion.continuation(now)
    return Trajectory(prefix,max(speed,1.),acceleration,now,speed,limit)


def future_risk(model,motion,now,horizon=3.,step=.2):
    clocks=np.unique(np.r_[np.arange(now,now+horizon,step),now+horizon])
    xy=np.asarray([motion.state(t)[0] for t in clocks]);mu,sd,code=model.predict(xy,clocks)
    q90=mu+1.281551565545*sd+70.
    eligible=(code<2)&(mu>=-88.)
    return dict(peak_margin_db=float(np.max(q90)),current_margin_db=float(q90[0]),
        current_mean_margin_db=float(mu[0]+70.),unknown=int(np.sum(code>=2)),
        eligible_peak_margin_db=float(np.max(q90[eligible])) if eligible.any() else None,
        receiver_times=clocks.tolist(),q90_margin_db=q90.tolist(),supported=(code<2).tolist())


class ScoutSafety:
    def __init__(self,settings,connector,home):
        self.settings=settings;self.connector=connector;self.home=home;self.serial=0

    def warning(self,model,motion,now,local_reading=None):
        s=self.settings;risk=future_risk(model,motion,now,s.scout_warning_horizon_s)
        reasons=[]
        if local_reading is not None and local_reading>=s.scout_warn_margin_db:reasons.append('scout_local_point_warning')
        if risk['eligible_peak_margin_db'] is not None and risk['eligible_peak_margin_db']>=-6.:
            reasons.append('scout_GP_approach_warning')
        if any(not v for v in risk['supported'][:max(1,int(s.prefix_s/.2))]):
            reasons.append('scout_committed_prefix_support_expired')
        return dict(t=now,event=bool(reasons),reasons=reasons,risk=risk,
            source='onboard noisy points + own-team received history + causal GP; no truth')

    def recovery_reserve(self,motion,now,flown):
        s=self.settings;prefix,initial,first=motion.continuation(now)
        route=joined(self.connector,prefix,[self.home])
        if not route:return dict(due=True,reason='no_recovery_geometry',earliest_recovery_s=None)
        travel=Trajectory(route,s.scout_speed,s.scout_acceleration,now,initial,first)
        distance=path_length(route)
        due=bool(travel.end_s+s.horizon_s>=s.maximum_seconds or
                 flown+distance+s.mapping_lead_m>=s.scout_cap_m)
        return dict(due=due,earliest_recovery_s=travel.end_s,return_length_m=distance,
            probe_reserve_s=s.horizon_s,reason='preserve_recovery_before_next_probe',
            risk_validated=False)

    def escape(self,model,motion,main_motion,now,observations,flown,returning=False):
        s=self.settings;prefix,initial,first=motion.continuation(now);position=prefix[0]
        raw=[];seen=set()
        def offer(targets,origin):
            route=joined(self.connector,prefix,targets)
            if not route or len(route)<2:return
            key=tuple(map(tuple,route))
            if key in seen:return
            seen.add(key)
            try:trajectory=Trajectory(route,s.scout_speed,s.scout_acceleration,now,initial,first)
            except ValueError:return
            home=self.connector.route(route[-1],self.home)
            if home is None:return
            if flown+path_length(route)+(0. if returning else path_length(home))>s.scout_cap_m+1e-7:return
            if now+trajectory.duration+(0. if returning else path_length(home)/s.scout_speed)>s.maximum_seconds:return
            raw.append((trajectory,origin))
        if returning:
            offer([self.home],'return_direct')
            for offset in ([0.,-6.],[0.,6.],[-6.,0.],[6.,0.]):
                offer([(np.asarray(prefix[-1])+offset).tolist(),self.home],'return_side_branch')
        else:
            safe={}
            for row in observations:
                # May include the scout's own immediate, not-yet-uplinked points.
                if row['sample_time_s']>now+1e-8 or now-row['sample_time_s']>12.:continue
                if row['margin_db']<=s.scout_clear_margin_db:
                    safe[tuple(row['position_m'])]=row['sample_time_s']
            for point,_ in sorted(safe.items(),key=lambda item:-item[1]):
                if math.dist(point,position)>=2.:offer([list(point)],'recent_measured_clear_anchor')
            for radius in (6.,10.,14.):
                for angle in np.arange(0.,2*np.pi,np.pi/4):
                    target=(np.asarray(prefix[-1])+radius*np.array([math.cos(angle),math.sin(angle)])).tolist()
                    offer([target],'local_escape_branch')
        candidates=[];rejected=[]
        for index,(trajectory,origin) in enumerate(raw):
            branch_id=f'X{index+1:03d}'
            horizon=min(s.prefix_s if returning else 6.,trajectory.duration)
            risk=future_risk(model,trajectory,now,horizon)
            if risk['unknown']:
                rejected.append(dict(branch_id=branch_id,reason='unknown_escape_prefix'));continue
            if any(math.dist(trajectory.state(t)[0],main_motion.state(t)[0])<s.separation_m-1e-6
                   for t in np.arange(now,now+min(trajectory.duration,6.)+.001,.1)):
                rejected.append(dict(branch_id=branch_id,reason='team_separation'));continue
            endpoint=risk['q90_margin_db'][-1]
            if risk['peak_margin_db']>=0.:
                rejected.append(dict(branch_id=branch_id,reason='predicted_outage_in_escape_prefix'));continue
            if not returning and endpoint>=-10.:
                rejected.append(dict(branch_id=branch_id,reason='escape_does_not_reach_clearer_area'));continue
            candidates.append(dict(branch_id=branch_id,xy=trajectory.route,origin=origin,
                speed_mps=s.scout_speed,duration_s=trajectory.duration,
                peak_q90_margin_db=risk['peak_margin_db'],end_q90_margin_db=endpoint,
                return_length_m=0. if returning else path_length(self.connector.route(trajectory.route[-1],self.home))))
        audit=dict(t=now,candidates=candidates,rejected=rejected,generated=len(raw),
            selected_by='numerical_supported_risk_then_escape_duration',truth_queries=0)
        if not candidates:return None,dict(audit,reason='no_supported_escape_branch')
        chosen=min(candidates,key=lambda c:(c['peak_q90_margin_db'],c['end_q90_margin_db'],c['duration_s'],c['branch_id']))
        self.serial+=1;chosen=deepcopy(chosen)
        chosen.update(task_id=f'E{self.serial:03d}',kind='return' if returning else 'escape',
            issued_s=now,status='executing',decision_deadline_s=s.maximum_seconds,
            reason='recover_home' if returning else 'immediate_GP_warning_withdrawal')
        audit['selected_branch_id']=chosen['branch_id']
        return chosen,audit


class LeadGuard:
    def __init__(self,settings):self.settings=settings

    def evaluate(self,now,route,main_motion,scout_motion,received,scout_mode,holding):
        s=self.settings;remaining=path_length(route);scout=scout_motion.state(now)[0]
        lead,lateral=route_progress(scout,route)
        needed=min(s.resume_lead_m if holding else s.minimum_lead_m,remaining+2.)
        fresh=[]
        for row in received:
            if row['platform']!='S' or row['receive_time_s']>now+1e-8 or now-row['sample_time_s']>s.front_sample_age_s:continue
            advance,side=route_progress(row['position_m'],route)
            if advance>=min(s.minimum_lead_m,remaining+2.)-1e-6 and side<=s.corridor_m:fresh.append(row['observation_id'])
        future_gaps=[]
        for clock in np.arange(now,now+2.01,.25):
            m,_=route_progress(main_motion.state(clock)[0],route)
            q,side=route_progress(scout_motion.state(clock)[0],route)
            future_gaps.append((q-m,min(s.minimum_lead_m,max(2.,remaining-m+2.)),side))
        reasons=[]
        if scout_mode in ('escape','escape_infeasible','recovering'):reasons.append('scout_withdrawing')
        if lead<needed-1e-6 or lateral>s.corridor_m:reasons.append('insufficient_forward_position')
        if not fresh:reasons.append('no_fresh_ahead_scout_measurement')
        if any(gap<minimum-1e-6 or side>s.corridor_m for gap,minimum,side in future_gaps):
            reasons.append('committed_forward_gap_will_close')
        return dict(t=now,ready=not reasons,reasons=reasons,lead_m=lead,lateral_m=lateral,
            required_lead_m=needed,remaining_m=remaining,ahead_observation_ids=fresh,
            predicted_min_gap_m=min(v[0] for v in future_gaps),scout_mode=scout_mode)
