"""Single-UAV causal protection and paper-style short sampling movements.

These functions receive only GP, actual own breadcrumb positions and geometry.
No private propagation model or source specification enters their arguments.
"""
from copy import deepcopy
import math
import numpy as np

from .cooperative import Trajectory
from .paper_information import weighted_path
from .path_metrics import path_length


def simplify(route,connector):
    """Remove redundant collinear stops without changing a planned grid bend."""
    points=[]
    for p in route:
        if points and math.dist(points[-1],p)<1e-8:continue
        while len(points)>1:
            a,b=np.asarray(points[-2]),np.asarray(points[-1]);c=np.asarray(p)
            u,v=b-a,c-b
            if abs(u[0]*v[1]-u[1]*v[0])>1e-7 or u@v<0 or not connector.edge(a,c):break
            points.pop()
        points.append(list(p))
    return points


def risk(model,motion,now,horizon):
    times=np.unique(np.r_[np.arange(now,now+max(0.,horizon),.1),now+max(0.,horizon)])
    xy=np.asarray([motion.state(t)[0] for t in times]);mu,sd,code=model.predict(xy,times)
    q=mu+1.281551565545*sd+70.
    eligible=(code<2)&(mu>=-84.)
    return dict(unknown=int(sum(code>=2)),peak_db=float(q.max()),end_db=float(q[-1]),
        peak_mean_db=float(mu.max()+70.),end_mean_db=float(mu[-1]+70.),
        eligible_peak_db=float(q[eligible].max()) if eligible.any() else None,
        current_mean_db=float(mu[0]+70.),current_q90_db=float(q[0]))


def warning(model,motion,now,reading=None):
    preview=risk(model,motion,now,1.5)
    reasons=[];advice=[]
    if reading is not None and reading>=-9.:advice.append('actual_noisy_point_margin')
    if preview['eligible_peak_db'] is not None and preview['eligible_peak_db']>=-3.:
        advice.append('GP_near_term_risk')
    # Uncertainty alone in the 1.5s preview is an advisory to slow/replan,
    # rather than a requirement that an entire long retreat be certified.
    prefix,speed,limit=motion.continuation(now)
    brake=Trajectory(prefix,max(speed,1.),3.,now,speed,limit)
    stop=risk(model,brake,now,brake.duration)
    if reading is not None and reading>=-3.:reasons.append('actual_noisy_point_critical')
    if stop['eligible_peak_db'] is not None and stop['eligible_peak_db']>=0. and stop['peak_mean_db']>=-1.:
        reasons.append('GP_braking_risk_with_high_mean')
    return dict(event=bool(reasons),advisory=bool(advice),advisory_reasons=advice,reasons=reasons,risk=preview,braking_risk=stop,
        inputs='onboard actual noisy point and frozen causal GP only')


def retreat(model,motion,trace,now,flown,connector,rolling=False):
    prefix,initial,first=motion.continuation(now)
    reverse=[prefix[-1]]
    if math.dist(prefix[-1],prefix[0])>1e-8:reverse.append(prefix[0])
    for row in reversed(trace):
        if math.dist(reverse[-1],row['xy'])>=1.:reverse.append(row['xy'])
        if path_length(reverse)>=10.:break
    options=[];rejected=[]
    for end in range(2,len(reverse)+1):
        route=simplify(prefix[:-1]+reverse[:end],connector)
        if not all(connector.edge(a,b) for a,b in zip(route,route[1:])):continue
        tail=connector.route(route[-1],[110.,50.])
        if tail is None or flown+path_length(route)+path_length(tail)>125.+1e-7:
            rejected.append(dict(end=end,reason='complete_task_distance'));continue
        trajectory=Trajectory(route,5.,3.,now,initial,first)
        if trajectory.end_s+path_length(tail)/5.>90.:continue
        horizon=min(trajectory.duration,max(.05,math.ceil(now+1e-7)-now)) if rolling else trajectory.duration
        check=risk(model,trajectory,now,horizon)
        rejected_risk=check['peak_mean_db']>=0. if rolling else (check['peak_db']>=0. or check['end_db']>=-9.)
        if check['unknown'] or rejected_risk:
            rejected.append(dict(end=end,reason='unverified_retreat',risk=check));continue
        mu,sd,code=model.predict([route[-1]],[now])
        if rolling and (code[0]>=2 or mu[0]+70.>=check['current_mean_db']-.5):continue
        options.append(dict(route=route,duration_s=trajectory.duration,check=check,
            endpoint_current_mean_db=float(mu[0]+70.),validated_until_s=now+horizon,
            whole_retreat_certified=not rolling,
            risk_policy='supported mean and actual breadcrumbs; q90 reported, not a certificate' if rolling else 'whole-horizon q90'))
    if not options:return None,dict(candidates=[],rejected=rejected,truth_queries=0)
    selected=min(options,key=lambda x:(x['endpoint_current_mean_db'] if rolling else x['check']['end_db'],x['duration_s']))
    return selected,dict(candidates=options,rejected=rejected,truth_queries=0,
        origin='brake_then_reverse_actual_breadcrumbs')


def probe(model,now,position,flown,baseline,connector,price_window,initial_speed=0.):
    """Equation 27/32 component: maximal uncertainty target among safe short routes.

    Local targets return to a complete task suffix with <=6m extra distance.
    Future readouts are unknown. This is a sampling component, not a claim
    that marginal uncertainty reduction necessarily improves mission cost.
    """
    audit=dict(candidates=[],rejected=[],truth_queries=0,eta=.75,
        policy='max_uncertainty_target_then_paper_minimum_cost_grid_route',
        maximum_extra_length_m=6.,maximum_sensing_duration_s=7.)
    if initial_speed>.01:return None,dict(audit,reason='probe_requires_stopped_branch_root')
    nodes=connector.nodes
    local={k:p for k,p in nodes.items() if math.dist(position,p)<=6.}
    keys=list(local);xy=np.asarray([local[k] for k in keys])
    clocks=now+np.linalg.norm(xy-position,axis=1)/3.+1.
    mu,sd,code=model.predict(xy,clocks)
    eligible={k:float(s*s/225.) for k,m,s,c in zip(keys,mu,sd,code) if c<2 and m+1.281551565545*s<-76.}
    if not eligible:return None,dict(audit,reason='no_supported_low_risk_probe')
    start=min(eligible,key=lambda k:math.dist(position,nodes[k]))
    attach=connector.route(position,nodes[start])
    if attach is None:return None,dict(audit,reason='no_grid_attachment')
    # Candidate target must differ laterally from the selected task corridor.
    def side(p):
        a=np.asarray(position);b=np.asarray(baseline[1]);v=b-a
        u=np.asarray(p)-a
        return abs(float(v[0]*u[1]-v[1]*u[0]))/max(np.linalg.norm(v),1e-8)
    forward=np.asarray(baseline[1])-position
    targets=sorted((k for k in eligible if 3.<=math.dist(position,nodes[k])<=6. and side(nodes[k])>=2.5
        and (np.asarray(nodes[k])-position)@forward>=0.),
        key=lambda k:(-eligible[k],k))[:16]
    for target in targets:
        route,paper_cost,_=weighted_path(connector,start,target,eligible,speed=3.)
        if route is None:continue
        prefix=simplify(attach[:-1]+route,connector)
        options=[]
        for j in range(1,len(baseline)):
            join=connector.route(prefix[-1],baseline[j])
            if join:options.append(prefix[:-1]+simplify(join+baseline[j+1:],connector))
        if not options:continue
        # Preserve the actual probe's stops and target. Simplifying across
        # that boundary would silently change its executed arrival clock.
        complete=min(options,key=path_length)
        extra=path_length(complete)-path_length(baseline)
        if extra>6. or flown+path_length(complete)>125.+1e-7:
            audit['rejected'].append(dict(target=nodes[target],reason='complete_task_distance'));continue
        flight=Trajectory(prefix,3.,3.,now)
        sample_time=float(math.ceil(flight.end_s-1e-8))
        if sample_time-now>7.:
            audit['rejected'].append(dict(target=nodes[target],reason='probe_too_long'));continue
        target_index=next((j for j,p in enumerate(complete) if math.dist(p,prefix[-1])<1e-8),None)
        if target_index is None:continue
        fulltime=sample_time+Trajectory(complete[target_index:],5.,3.,sample_time).duration
        if fulltime>90.:continue
        check=risk(model,flight,now,sample_time-now)
        if check['unknown'] or check['peak_db']>=-6.:
            audit['rejected'].append(dict(target=nodes[target],reason='actual_clock_risk',risk=check));continue
        # All task routes retain one common frozen GP pricing window. Probe
        # risk is checked for its complete short horizon, including dwell.
        tail=Trajectory(complete[target_index:],5.,3.,sample_time)
        p0,t0,d0=flight.quadrature(price_window)
        p1,t1,d1=tail.quadrature(max(0.,now+price_window-sample_time))
        pts=np.concatenate([p0,p1]);ts=np.r_[t0,t1];ds=np.r_[d0,d1]
        m,s,c=model.predict(pts,ts)
        if any(c>=2):continue
        row=dict(target=nodes[target],prefix=prefix,complete_route=complete,
            sample_time_s=sample_time,estimated_extra_length_m=extra,
            probe_arrival_s=flight.end_s,complete_arrival_s=tail.end_s,
            planned_motion='3m/s probe, on-target dwell to real 1Hz tick, 5m/s task suffix',
            target_uncertainty=eligible[target],paper_cost=paper_cost,check=check,
            price_window_s=price_window,complete_length_m=path_length(complete),
            window_power_ds=float(ds@10**((m+1.281551565545*s+80.)/10.)),
            future_readout_used=False,actual_target_sample_required=True)
        audit['candidates'].append(row)
    if not audit['candidates']:return None,dict(audit,reason='no_feasible_short_probe')
    chosen=min(audit['candidates'],key=lambda x:(-x['target_uncertainty'],x['paper_cost']))
    return deepcopy(chosen),dict(audit,selected_target=chosen['target'],reason='paper_style_target_and_route')
