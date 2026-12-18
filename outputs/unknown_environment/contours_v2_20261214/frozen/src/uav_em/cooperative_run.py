"""Registered CPU-only single/dual comparison with causal delayed point sensing."""
from dataclasses import asdict
from copy import deepcopy
from pathlib import Path
import json
import math
import re
import time
import numpy as np
from .cooperative import (SamplingSettings,Trajectory,GridConnector,ScoutPlanner,
    history_received,main_routes,plan_main,risk_check)
from .mission import NOMINAL,fit,geometry
from .path_metrics import path_length
from .link import reference_link
from .outcome import MissionRules,MissionTracker
from .io import ROOT,write,read,digest,utc,atomic


class RunBudget:
    def __init__(self, wall_s=1200., maximum_bytes=150_000_000, out=None):
        self.began=time.perf_counter();self.wall_s=wall_s;self.out=out;self.maximum_bytes=maximum_bytes
        self.counters=dict(sensor_draws=0,truth_receivers=0,scout_rounds=0,main_events=0)
    def check(self,**charges):
        if time.perf_counter()-self.began>self.wall_s:raise RuntimeError('cooperative run wall budget exhausted')
        for key,value in charges.items():self.counters[key]+=value
        if self.counters['sensor_draws']>500 or self.counters['truth_receivers']>500_000:
            raise RuntimeError('cooperative run data budget exhausted')
        if self.counters['scout_rounds']>100 or self.counters['main_events']>100:
            raise RuntimeError('cooperative run event budget exhausted')
        if self.out and time.perf_counter()-getattr(self,'last_storage_check',0.)>1.:
            self.last_storage_check=time.perf_counter()
            if sum(p.stat().st_size for p in self.out.rglob('*') if p.is_file())>self.maximum_bytes:
                raise RuntimeError('cooperative evidence storage exhausted')


class WarningLatch:
    """Route risk/surprise/support events; packet arrival alone never replans."""
    def __init__(self):self.active=False;self.last_score=None;self.unknown=False
    def evaluate(self,model,motion,now,surprise=None):
        points,clocks,_=motion.quadrature(6.,.5)
        # The trajectory can have started earlier; queries are the current suffix.
        clocks=np.arange(now+.25,min(now+6.,motion.end_s)+1e-8,.5)
        if not len(clocks):return dict(event=False,reasons=[],t=now,score_margin_db=None)
        points=np.asarray([motion.state(t)[0] for t in clocks]);mu,sd,code=model.predict(points,clocks)
        eligible=(code<2)&(mu>=-84.)
        score=float(np.max((mu+1.645*sd)[eligible])) if eligible.any() else None
        high=score is not None and score>=-78.
        reasons=[]
        if high and (not self.active or self.last_score is None or score>=self.last_score+2.5):
            reasons.append('gp_risk_crossing' if not self.active else 'gp_risk_worsening')
        unknown=bool(np.any(code[clocks<=now+2.+1e-8]>=2))
        if unknown and not self.unknown:reasons.append('gp_committed_prefix_support_expired')
        if surprise and surprise['supported'] and abs(surprise['residual_db'])>=max(4.,2.5*surprise['observation_std_db']):
            reasons.append('gp_frozen_new_point_surprise')
        if reasons:self.last_score=score
        self.active=high;self.unknown=unknown
        return dict(event=bool(reasons),reasons=reasons,t=now,score_margin_db=None if score is None else score+70.,
            unknown_prefix=unknown,forecast_surprise=surprise,trigger='causal GP; not periodic planning')


def simulate(world, seed, cooperative=True, settings=None, budget=None, save_event=None):
    """Causal two-agent execution; scout withdrawal and lead guard precede travel."""
    from .cooperative_control import ScoutSafety,LeadGuard,route_progress,braking_motion,future_risk
    s=settings or SamplingSettings();budget=budget or RunBudget();began=time.perf_counter()
    link=reference_link();ref=link.reference;geo=geometry();connector=GridConnector(geo,s.grid_m)
    home=[10.,46.];now=0.;dt=.05
    motion=Trajectory([NOMINAL[0]] if cooperative else NOMINAL,s.main_speed,s.main_acceleration,0.)
    scout=Trajectory([home],s.scout_speed,s.scout_acceleration,0.)
    desired=deepcopy(NOMINAL);main_speed=s.main_speed;holding=cooperative
    main_tracker=MissionTracker(MissionRules(reference=ref,objective='distance_power',reward_scale=500.))
    scout_tracker=MissionTracker(MissionRules(reference=ref,objective='distance_power',maximum_distance_m=s.scout_cap_m,reward_scale=500.))
    observations=[];pending=[];onboard=[];frames=[];events=[];tasks=[];warnings=[];validations=[]
    scout_events=[];guard_events=[];lead_trace=[];received_ids=set()
    latch=WarningLatch();planner=ScoutPlanner(s,connector,home);safety=ScoutSafety(s,connector,home);guard=LeadGuard(s)
    task=None;mode='acquire' if cooperative else 'inactive';next_scout_plan=0.;returning=False
    model=fit([],0.);scout_model=fit([],0.);next_sensor={'M':0.,'S':0.};ticks={'M':0,'S':0}
    main_detail='wait_for_forward_scout' if cooperative else None;scout_detail=mode;failure=None;last_guard=None
    last_escape_plan=-math.inf;last_escape_peak=None;next_recovery_check=0.

    def truth(xy,clock):budget.check(truth_receivers=1);return float(world.truth(xy,clock))
    for tracker,pos in ((main_tracker,NOMINAL[0]),(scout_tracker,home)):
        if tracker is scout_tracker and not cooperative:continue
        tracker.observe_executed(0.,pos,ref.to_margin(truth(pos,0.)))
    if main_tracker.reason is not None:motion=Trajectory([main_tracker.last_position_m],s.main_speed,s.main_acceleration,0.)

    def clean(route):
        result=[]
        for point in route:
            if not result or math.dist(result[-1],point)>1e-7:result.append(list(point))
        return result

    def intent():
        if not holding:return motion.suffix(now)
        active=motion.suffix(now)
        return clean(active+desired[1:])

    def intended_motion():
        route=intent()
        return Trajectory(route,main_speed,s.main_acceleration,now,motion.state(now)[1],motion.speed)

    def close_task(status):
        nonlocal task
        if task:
            task.update(status=status,closed_s=now,actual_end_m=scout.state(now)[0])
            tasks[-1].update(deepcopy(task));task=None

    def adopt_scout(selected):
        nonlocal scout,task,scout_detail
        _,initial,first=scout.continuation(now)
        scout=Trajectory(selected['xy'],selected['speed_mps'],s.scout_acceleration,now,initial,first)
        task=dict(selected,status='executing');tasks.append(deepcopy(task));scout_detail=selected['kind']

    def scout_event(kind,**facts):
        row=dict(t=now,kind=kind,**facts);scout_events.append(row)
        if save_event:save_event('scout_control',row)

    def hold_main(reason):
        nonlocal motion,holding,desired,main_detail
        if not holding:
            route=intent();brake=braking_motion(motion,now,s.main_acceleration)
            desired=clean([brake.route[-1],*route[1:]]);motion=brake;holding=True
        main_detail=reason

    def frame():
        grid=geo.grid().reshape(-1,2);budget.check(truth_receivers=len(grid))
        mean,sd,code=model.predict(grid,np.full(len(grid),now))
        main_xy,main_v,_=motion.state(now);scout_xy,scout_v,_=scout.state(now)
        route=intent();lead,side=route_progress(scout_xy,route) if len(route)>1 else (0.,math.dist(main_xy,scout_xy))
        return dict(t=now,main_xy=main_xy,main_speed_mps=main_v,main_holding=holding,
            scout_xy=scout_xy if cooperative else None,scout_speed_mps=scout_v if cooperative else None,
            scout_mode=mode,scout_lead_m=lead,scout_lateral_m=side,
            main_stop=main_tracker.reason,scout_stop=scout_tracker.reason if cooperative else None,
            main_detail=main_detail,scout_detail=scout_detail,main_route=route,
            scout_route=scout.suffix(now) if cooperative else [],task=deepcopy(task),
            main_flown_m=main_tracker.distance_m,scout_flown_m=scout_tracker.distance_m,
            main_J=main_tracker.distance_m+main_tracker.power_ds_m,
            main_energy_wh=main_tracker.time_s*s.flight_power_w/3600.,main_event_count=len(events),
            received_main=sum(p['platform']=='M' for p in observations),received_scout=sum(p['platform']=='S' for p in observations),
            truth_grid=world.truth(grid,now).tolist(),sources=world.source_positions_for_evaluation(now),
            gp=dict(margin=(mean+70.).tolist(),std=sd.tolist(),support=(code<2).tolist()),
            belief_observation_ids=[p['observation_id'] for p in observations],
            latest_scout_control=deepcopy(scout_events[-1]) if scout_events else None)

    try:
        while now<=s.maximum_seconds+1e-8:
            budget.check();main_xy,main_v,_=motion.state(now);scout_xy,scout_v,_=scout.state(now)
            local_reading=None;new_local=False;main_route_changed=False
            for platform,xy,tracker in (('M',main_xy,main_tracker),('S',scout_xy,scout_tracker)):
                if platform=='S' and not cooperative or tracker.reason is not None:continue
                if now+1e-8<next_sensor[platform]:continue
                old=scout_model if platform=='S' else model
                mu,sd,code=old.predict([xy],[now])
                prediction=dict(query_frozen_at_s=now,posterior_frozen_at_s=old.now,
                    mean_margin_db=float(mu[0]+70.),observation_std_db=float(math.sqrt(sd[0]**2+1.)),
                    supported=bool(code[0]<2),prediction_kind='premeasurement_frozen_posterior_query',
                    not_a_prospective_motion_forecast=True)
                budget.check(sensor_draws=1)
                rng=np.random.default_rng(np.random.SeedSequence([seed,0 if platform=='M' else 1,ticks[platform]]))
                margin=ref.to_margin(truth(xy,now))+float(rng.normal(0.,1.))
                route=intent();lead,side=route_progress(xy,route) if len(route)>1 else (0.,0.)
                row=dict(observation_id=f'{platform}{ticks[platform]:04d}',platform=platform,
                    position_m=list(xy),sample_time_s=now,receive_time_s=round(now+(s.uplink_s if platform=='S' else 0.),8),
                    margin_db=float(margin),prediction=prediction,lead_at_sample_m=lead,lateral_at_sample_m=side,scout_mode=mode)
                pending.append(row);ticks[platform]+=1;next_sensor[platform]=round(next_sensor[platform]+1.,8)
                if platform=='S':onboard.append(row);local_reading=margin;new_local=True
            fresh=[p for p in pending if p['receive_time_s']<=now+1e-8]
            pending=[p for p in pending if p['receive_time_s']>now+1e-8]
            surprise=None
            for row in fresh:
                if row['observation_id'] in received_ids:raise ValueError('duplicate sensor packet')
                received_ids.add(row['observation_id']);observations.append(row)
                check=dict(observation_id=row['observation_id'],platform=row['platform'],sample_s=row['sample_time_s'],
                    receive_s=row['receive_time_s'],residual_db=row['margin_db']-row['prediction']['mean_margin_db'],
                    supported=row['prediction']['supported'],observation_std_db=row['prediction']['observation_std_db'],frozen_before_measurement=True)
                validations.append(check)
                if row['platform']=='M':surprise=check
            if fresh:model=fit(history_received(observations,now),now)
            if cooperative and (fresh or new_local):
                local=[dict(p,receive_time_s=p['sample_time_s']) for p in onboard]
                scout_history=[p for p in observations if p['platform']=='M']+local
                scout_model=fit(history_received(scout_history,now),now)

            if main_tracker.reason is None and (fresh or not events):
                planned=intended_motion();warning=latch.evaluate(model,planned,now,surprise)
                if not events:warning.update(event=True,reasons=['initial_route_commit'])
                warnings.append(warning)
                if warning['event']:
                    budget.check(main_events=1);event_began=time.perf_counter();old_route=intent()
                    before_model=fit(history_received([r for r in observations if r['platform']=='M'],now),now)
                    chosen,audit=plan_main(model,now,main_xy,old_route,main_tracker.distance_m,motion,s,connector,
                        seed+31*len(events),scout if cooperative and scout_tracker.reason is None else None)
                    _,initial,first=motion.continuation(now)
                    new=Trajectory(chosen['xy'],chosen['speed_mps'],s.main_acceleration,now,initial,first)
                    probe,ts,_=new.quadrature(audit['common_window_s']);_,own_sd,own_code=before_model.predict(probe,ts)
                    _,shared_sd,shared_code=model.predict(probe,ts)
                    event=dict(event_id=f'M{len(events)+1:03d}',t=now,warning=warning,position_m=main_xy,
                        old_route=old_route,selected=chosen,**audit,
                        shared_scout_observation_ids=[r['observation_id'] for r in observations if r['platform']=='S'],
                        information_effect=dict(probe_xy=probe.tolist(),probe_times=ts.tolist(),own_only_std=own_sd.tolist(),
                            shared_std=shared_sd.tolist(),own_only_supported=(own_code<2).tolist(),shared_supported=(shared_code<2).tolist(),
                            mean_std_reduction_db=float(np.mean(own_sd-shared_sd)) if len(ts) else 0.),compute_wall_s=time.perf_counter()-event_began)
                    events.append(event);main_speed=chosen['speed_mps'];main_route_changed=len(events)>1
                    if holding:
                        brake=braking_motion(motion,now,s.main_acceleration)
                        desired=clean([brake.route[-1],*chosen['xy'][len(brake.route):]])
                        motion=brake
                    else:motion=new;desired=deepcopy(chosen['xy'])
                    if save_event:save_event('main',event)

            if cooperative and scout_tracker.reason is None:
                if main_tracker.reason is not None and not returning:
                    returning=True;close_task('closed_main_terminal');mode='recovering';next_scout_plan=now
                if not returning and now>=next_recovery_check-1e-8:
                    next_recovery_check=now+.5
                    reserve=safety.recovery_reserve(scout,now,scout_tracker.distance_m)
                    if reserve['due']:
                        returning=True
                        if mode!='escape':close_task('cancelled_recovery_reserve');mode='recovering'
                        next_scout_plan=now
                        scout_event('proactive_budget_recovery',reserve=reserve)
                if main_route_changed and task and task['kind'] not in ('escape','return'):
                    close_task('cancelled_main_branch_changed');mode='acquire';next_scout_plan=now
                warning=safety.warning(scout_model,scout,now,local_reading)
                current_risk=warning['risk']
                escape_worsening=(mode=='escape' and now-last_escape_plan>=.2 and
                    current_risk['peak_margin_db']>=-1. and
                    (last_escape_peak is None or current_risk['peak_margin_db']>last_escape_peak+1.))
                if warning['event'] and (mode not in ('escape','escape_infeasible') or escape_worsening):
                    close_task('cancelled_warning')
                    stop_main=braking_motion(motion,now,s.main_acceleration)
                    selected,audit=safety.escape(scout_model,scout,stop_main,now,onboard+observations,scout_tracker.distance_m)
                    scout_event('warning_withdrawal',warning=warning,response_s=now,response_delay_s=0.,
                        selected=selected,escape_graph=audit,onboard_observation_ids=[p['observation_id'] for p in onboard],
                        received_main_observation_ids=[p['observation_id'] for p in observations if p['platform']=='M'],
                        belief_frozen_at_s=scout_model.now)
                    if selected:
                        adopt_scout(selected);mode='escape';last_escape_plan=now;last_escape_peak=current_risk['peak_margin_db']
                        next_scout_plan=now+s.prefix_s
                    else:
                        scout=braking_motion(scout,now,s.scout_acceleration);mode='escape_infeasible'
                        scout_detail='escape_infeasible';next_scout_plan=now+s.prefix_s
                if mode=='escape_infeasible' and now>=scout.end_s-1e-8:
                    scout_tracker.terminate('mission_constraint');scout_detail='escape_infeasible'
                elif mode=='escape':
                    clear=(current_risk['current_margin_db']<=s.scout_clear_margin_db and
                        current_risk['peak_margin_db']<-10. and not current_risk['unknown'])
                    if now>=scout.end_s-1e-8 and clear:
                        close_task('completed_withdrawal');mode='recovering' if returning else 'acquire'
                        scout_event('withdrawal_clear',clearance=current_risk);next_scout_plan=now
                    elif now>=scout.end_s-1e-8 and not clear and now>=next_scout_plan-1e-8:
                        selected,audit=safety.escape(scout_model,scout,braking_motion(motion,now,s.main_acceleration),now,
                            onboard+observations,scout_tracker.distance_m)
                        next_scout_plan=now+s.prefix_s
                        if selected:
                            close_task('continued_withdrawal');adopt_scout(selected)
                            scout_event('withdrawal_continue',selected=selected,escape_graph=audit)
                elif mode!='escape_infeasible':
                    if task and (now>=scout.end_s-1e-8 or now>task.get('decision_deadline_s',math.inf)):
                        close_task('completed' if now>=scout.end_s-1e-8 else 'deadline_expired');next_scout_plan=now
                    planned=intended_motion() if main_tracker.reason is None else Trajectory([main_xy],main_speed,s.main_acceleration,now)
                    lead,side=route_progress(scout_xy,planned.route) if len(planned.route)>1 else (0.,0.)
                    if task and not returning and mode=='mapping' and (lead<s.minimum_lead_m or side>s.corridor_m):
                        close_task('cancelled_lost_front');mode='acquire';next_scout_plan=now
                    if returning and math.dist(scout_xy,home)<1e-6:
                        scout=Trajectory([home],s.scout_speed,s.scout_acceleration,now);scout_detail='landing'
                    elif now>=next_scout_plan-1e-8 and (task is None or returning):
                        budget.check(scout_rounds=1);next_scout_plan=now+s.prefix_s
                        if returning:
                            selected,audit=safety.escape(scout_model,scout,motion,now,onboard+observations,
                                scout_tracker.distance_m,returning=True)
                            if selected:
                                close_task('return_prefix_revalidated');adopt_scout(selected);mode='recovering'
                            else:
                                selected,audit=safety.escape(scout_model,scout,motion,now,onboard+observations,scout_tracker.distance_m)
                                if selected:
                                    close_task('return_requires_withdrawal');adopt_scout(selected);mode='escape'
                                else:scout=braking_motion(scout,now,s.scout_acceleration);mode='escape_infeasible';scout_detail=mode
                            scout_event('recovery_branch',selected=selected,escape_graph=audit)
                        elif task is None:
                            prefix,_,_=motion.continuation(now)
                            route=intent();routes=main_routes(route[0],route,connector,prefix)
                            routes=[r for r in routes if main_tracker.distance_m+path_length(r)<=125.+1e-8]
                            selected,audit=planner.propose(scout_model,now,scout,planned,main_xy,routes,
                                onboard+observations,scout_tracker.distance_m,next_sensor['S'],
                                holding=holding,separation_motion=motion)
                            if selected:
                                adopt_scout(selected);mode='acquire' if lead<s.mapping_lead_m or side>s.corridor_m else 'mapping'
                            else:
                                scout=braking_motion(scout,now,s.scout_acceleration)
                                mode='acquire';scout_detail='acquiring_front_no_supported_task'
                                home_route=joined_return(connector,scout.route,home)
                                if home_route:
                                    recovery=Trajectory(home_route,s.scout_speed,s.scout_acceleration,now,
                                        scout.state(now)[1],scout.speed)
                                    reserve_low=(recovery.end_s+s.horizon_s>=s.maximum_seconds or
                                        scout_tracker.distance_m+path_length(home_route)+s.mapping_lead_m>=s.scout_cap_m)
                                    if reserve_low:
                                        returning=True;mode='recovering';next_scout_plan=now
                                        scout_event('probe_budget_recovery',return_deadline_s=recovery.end_s,
                                            reason='no_forward_task_with_probe_and_recovery_reserve')
                            if save_event:save_event('scout',dict(t=now,selected=selected,audit=audit,
                                observation_ids=[p['observation_id'] for p in observations],onboard_observation_ids=[p['observation_id'] for p in onboard]))

            if cooperative and main_tracker.reason is None:
                route=intent()
                forecast_main=intended_motion() if holding else motion
                lead_state=guard.evaluate(now,route,forecast_main,scout,observations,mode,holding)
                lead_state['main_speed_mps']=motion.state(now)[1];lead_state['holding_before']=holding
                lead_trace.append(lead_state)
                if scout_tracker.reason is not None:
                    hold_main('scout_unavailable_braking')
                    if now>=motion.end_s-1e-8:main_tracker.terminate('policy_invalid');main_detail='scout_unavailable'
                elif not lead_state['ready']:
                    hold_main('wait_for_forward_scout' if mode!='escape' else 'scout_withdrawing_main_wait')
                elif holding and now>=motion.end_s-1e-8:
                    candidate=Trajectory(desired,main_speed,s.main_acceleration,now)
                    risk=future_risk(model,candidate,now,s.prefix_s)
                    if not risk['unknown'] and risk['peak_margin_db']<0.:
                        motion=candidate;holding=False;main_detail='following_forward_scout'
                    else:main_detail='GP_release_prefix_blocked'
                transition=(holding,main_detail,mode)
                lead_state['holding_after']=holding
                if transition!=last_guard:
                    row=dict(lead_state,holding=holding,main_detail=main_detail,route_search_performed=False)
                    guard_events.append(row);last_guard=transition
                    if save_event:save_event('coordination',row)
            if abs(now*2-round(now*2))<1e-7:frames.append(frame())
            if main_tracker.reason is not None and (not cooperative or scout_tracker.reason is not None):break
            following=round(now+dt,8)
            for tracker,trajectory,is_main in ((main_tracker,motion,True),(scout_tracker,scout,False)):
                if not is_main and not cooperative or tracker.reason is not None:continue
                point,_,_=trajectory.state(following);cap=125. if is_main else s.scout_cap_m
                ok=(tracker.distance_m+math.dist(tracker.last_position_m,point)<=cap+1e-7 and
                    s.initial_energy_wh-following*s.flight_power_w/3600.>=s.reserve_energy_wh)
                other=scout.state(following)[0] if is_main else motion.state(following)[0]
                if cooperative and math.dist(point,other)<s.separation_m-1e-6:ok=False
                tracker.observe_executed(following,point,ref.to_margin(truth(point,following)),
                    goal_reached=(is_main and math.dist(point,[110.,50.])<1e-7 or
                        not is_main and returning and math.dist(point,home)<1e-7),mission_constraints_ok=ok)
                if tracker.reason is not None:
                    if is_main:motion=Trajectory([point],main_speed,s.main_acceleration,following)
                    else:
                        scout=Trajectory([point],s.scout_speed,s.scout_acceleration,following)
                        scout_detail='returned' if tracker.reason=='arrived' else tracker.reason
            now=following
        if main_tracker.reason is None:main_tracker.terminate('time_limit')
        if cooperative and scout_tracker.reason is None:scout_tracker.terminate('time_limit');scout_detail='time_limit'
    except Exception as exc:
        failure=dict(type=type(exc).__name__,message=str(exc),t=now)
        if main_tracker.reason is None:main_tracker.terminate('infrastructure_interrupted')
        if cooperative and scout_tracker.reason is None:scout_tracker.terminate('infrastructure_interrupted')
    if not frames or abs(frames[-1]['t']-now)>1e-8:frames.append(frame())
    close_task('closed_'+str(scout_tracker.reason))
    metrics=main_tracker.metrics();moving=[p for p in lead_trace if p['main_speed_mps']>.1]
    forward=[p for p in moving if p['lead_m']>=min(s.minimum_lead_m,p['remaining_m']+2.)-1e-6 and p['lateral_m']<=s.corridor_m]
    warning_actions=[p for p in scout_events if p['kind']=='warning_withdrawal']
    metrics.update(stop=main_tracker.reason,compute_wall_s=time.perf_counter()-began,main_events=len(events),
        received_scout_points=sum(p['platform']=='S' for p in observations),received_main_points=sum(p['platform']=='M' for p in observations),
        scout_tasks=sum(t['kind'] not in ('escape','return') for t in tasks),
        scout_task_kinds={k:sum(t['kind']==k for t in tasks) for k in ('forward','cross_scan','revisit','escape','return')},
        scout_warning_count=len(warning_actions),scout_withdrawal_attempts=len(warning_actions),
        scout_clearance_count=sum(p['kind']=='withdrawal_clear' for p in scout_events),
        proactive_recovery_count=sum(p['kind']=='proactive_budget_recovery' for p in scout_events),
        maximum_withdrawal_response_s=max((p['response_delay_s'] for p in warning_actions),default=None),
        main_wait_for_scout_s=sum(p['holding_before'] for p in lead_trace)*dt,
        moving_with_front_scout_fraction=len(forward)/len(moving) if moving else None,
        uncovered_cruise_s=sum(p['main_speed_mps']>.1 and not p['holding_after'] and not p['ready'] for p in lead_trace)*dt,
        main_branch_operator_calls=len(events),offered_branch_nodes=sum(len(e['branch_proposal']['node_ids']) for e in events),
        scout_outcome=scout_detail if cooperative else 'not_present',scout_link_lost=cooperative and scout_tracker.reason=='link_lost',
        scout_length_m=scout_tracker.distance_m if cooperative else 0.,scout_energy_wh=scout_tracker.time_s*s.flight_power_w/3600. if cooperative else 0.,
        main_energy_wh=main_tracker.time_s*s.flight_power_w/3600.,
        team_complete=bool(main_tracker.reason=='arrived' and (not cooperative or scout_detail=='returned')),
        total_elapsed_s=now,training=False,LLM_calls=0,
        computation_clock='paused during CPU planning; communication delay advances physical clock',dynamic_safety_with_real_compute_delay_verified=False)
    return dict(schema='uav.cooperative_sampling.v2',arm='dual_numeric' if cooperative else 'single_numeric',
        public=dict(bounds=[120,100],start=[10,50],goal=[110,50],scout_home=home,
            obstacles=[[47,41,63,59],[17,44,25,56]],grid=dict(cols=31,rows=26,spacing=4)),
        frames=frames,observations=observations,pending_packets=pending,main_events=events,scout_tasks=tasks,warnings=warnings,
        scout_control_events=scout_events,coordination_events=guard_events,lead_trace=lead_trace,
        preupdate_validation=validations,metrics=metrics,failure=failure,derived_loss_dbm=link.interference_limit_dbm,settings=asdict(s))


def joined_return(connector,prefix,home):
    route=connector.route(prefix[-1],home)
    return prefix[:-1]+route if route else None


def freeze(run_id,seed,settings=None):
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{2,63}',run_id):raise ValueError('fresh simple run name required')
    if seed in (701,709,1601,1607,1609,1613,1619,1621) or not 0<seed<2**32:raise ValueError('fresh positive seed required')
    for row in read(ROOT/'assets/history/closed_runs.json')['runs']:
        if seed in row.get('eval_seeds',[])+row.get('train_seeds',[]):raise ValueError('closed seed excluded')
    s=settings or SamplingSettings();out=ROOT/'outputs'/run_id;out.mkdir(parents=True,exist_ok=False)
    contract=dict(schema='uav.cooperative_sampling.development.v1',run_id=run_id,seed=seed,utc=utc(),
        registered_arms=['single_numeric','dual_numeric'],settings=asdict(s),
        scene='one fixed synthetic_dynamic_v1 development scene; no winner-based selection or redraw',
        split='exploratory development only; no validation/test population claim',
        actors=['fixed_causal_GP','shared_branch_operator_all_offered_IDs','numeric_forward_sampler','immediate_scout_withdrawal','optimized_RRT_star'],
        implementation_revision='front_scout_immediate_withdrawal_shared_branch_operator_v2',
        public_input_allowlist=['received noisy point measurements from own team','own team state',
            'known building geometry','causal GP derivatives','committed motion plans'],
        actor_views=dict(main='received packets only; scout measurements delayed by .2s',
            scout='own actual noisy measurements immediately + received main points; own GP',
            shared_state='positions, committed motion and withdrawal flag; not unreceived sensor values'),
        forbidden_inputs=['true field','true sources','future measurements','other arm trajectory','replay'],
        resources=dict(total_wall_s=1200.,GPU_s=0.,GPU_memory_MiB=0,model_requests=0,context_tokens=0,output_tokens=0,
            maximum_evidence_bytes=150_000_000,sensor_draws=500,truth_receivers=500_000,
            scout_rounds=100,main_events=100),
        assumptions=dict(kinematics='point mass; finite longitudinal acceleration; zero-speed turns; no wind/full aircraft dynamics',
            communication='reliable independent telemetry with .2s scout uplink; task-band outage checked for both',
            energy='350W constant simulator assumption per UAV, including holds/return; no fabricated turn surcharge',
            separation_m=s.separation_m,scout_recovery='return to launch after main terminal; costs and failures retained',
            computation_clock='CPU inference/planning pauses simulated time; wall reported; no real-latency safety claim'),
        objective='main L + integral(P/P_ref ds); report scout time/distance/energy separately',
        support='unknown rejected inside common frozen window; unpriced tail reported',
        noise='per-platform sample-index independent streams; main stream equal between arms',
        training=False,SFT=False,LLM=False,old_authorizations_reused=False,
        stopping='first executed-point outage; collision/energy/length/90s; wall/data/nonfinite failure; all outcomes retained')
    hashes={}
    paths=[ROOT/'run.py',ROOT/'AGENTS.md',ROOT/'requirements.txt',
        *sorted((ROOT/'src/uav_em').glob('*.py')),*sorted((ROOT/'tests').glob('*.py')),
        ROOT/'docs/dual_uav_sampling_method.md',ROOT/'docs/dual_uav_front_safety.md']
    for p in paths:
        data=p.read_bytes();name=str(p.relative_to(ROOT));hashes[name]=digest(data)
        target=out/'frozen_source'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    write(out/'registration.json',dict(contract=contract,implementation=hashes))
    (out/'contract.md').write_text('# 双机数值补测第一版\n\n合同先于新场生成冻结。\n\n```json\n'+json.dumps(contract,ensure_ascii=False,indent=2)+'\n```\n')
    return out,s


def run(run_id,seed):
    out,s=freeze(run_id,seed);budget=RunBudget(out=out);records=[];error=None
    try:
        from .scenarios import dynamic_specifications,LocalWorld
        specifications=dynamic_specifications(run_id,[seed]);spec=next(iter(specifications.values()))
        write(out/'private_scenarios.json',specifications)
        for dual in (False,True):
            arm='dual_numeric' if dual else 'single_numeric'
            save=event_writer(out,arm,budget)
            record=simulate(LocalWorld(spec),seed,dual,s,budget,save)
            write(out/'flights'/(arm+'.json'),record);records.append(record)
            print(json.dumps(dict(arm=arm,metrics=record['metrics'],failure=record['failure']),ensure_ascii=False),flush=True)
        for name,sha in read(out/'registration.json')['implementation'].items():
            if digest((ROOT/name).read_bytes())!=sha:raise RuntimeError('frozen implementation changed: '+name)
        write(out/'results.json',dict(arms={r['arm']:r['metrics'] for r in records},
            interpretation='one exploratory same-scene comparison; failures are prefixes; no aggregate improvement claim',
            resources=budget.counters,compute_wall_s=time.perf_counter()-budget.began))
    except Exception as exc:
        error=dict(type=type(exc).__name__,message=str(exc))
        raise
    finally:
        write(out/'closed.json',dict(utc=utc(),error=error,recorded=len(records),training=False))
    from .cooperative_replay import export
    for record in records:export(record,out/(record['arm']+'.gif'))
    report(out,records)
    print(out,flush=True);return out


def event_writer(out,arm,budget):
    """Persist all numerical/controller event families with exclusive IDs."""
    counter={}
    allowed={'main','scout','scout_control','coordination'}
    def save(kind,event):
        if kind not in allowed:raise ValueError('unsupported cooperative event family')
        budget.check();counter[kind]=counter.get(kind,0)+1
        write(Path(out)/'events'/arm/f'{kind}_{counter[kind]:03d}.json',event)
    return save


def report(out,records):
    lines=['# 双 UAV 前方探测、预警脱离与公共分岔回放','',
        '本轮只运行纯数值方法。两组使用同一新动态场和相同主机噪声流；这是单场开发演示。',
        '左图是真场评估，右图是当时已收到点测的 GP。黄色主机、青色副机；灰色为未知。',
        '副机任务、预警脱离、前视间距及主机等待显示在图内；点测回传后才进入右图，副机本机保护可立即使用自己的点测。',
        '右图显示主机公共分岔节点，events中记录全部合法ID、分岔图及优化RRT*连接。','',
        '| 组别 | 主机结局 | 航程 m | 成功完整 J / 失败前缀 | 副机结局 | 副机航程 m |',
        '|---|---|---:|---:|---|---:|']
    for r in records:
        m=r['metrics'];lines.append(f"| {r['arm']} | {m['stop']} | {m['length_m']:.2f} | {m['L_plus_power_ds']:.2f} ({'完整' if m['arrived'] else '前缀'}) | {m['scout_outcome']} | {m['scout_length_m']:.2f} |")
    lines+=['','计算期间仿真时钟暂停，通信延迟进入执行时钟；本轮不验证真实计算延迟下的动态安全。',
        '两机采用有限纵向加速度的点质体、转角处停下；350W为场景能耗假设。副机返航单独计时计费。',
        '查看 registration.json、events/、flights/ 和 results.json 可追溯合同、全部任务及失败。']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
