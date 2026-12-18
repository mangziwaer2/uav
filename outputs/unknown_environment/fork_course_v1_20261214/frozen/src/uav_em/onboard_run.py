"""Finite-acceleration single-UAV task, onboard retreat, optional paper probe."""
from copy import deepcopy
from dataclasses import replace
import math
import re
import time
import numpy as np

from .io import ROOT,read,write,digest,utc
from .cooperative import SamplingSettings,Trajectory,GridConnector
from .cooperative_branch import branch_plan
from .mission import fit,NOMINAL
from .warning import EventWarningDetector
from .link import reference_link
from .outcome import MissionRules,MissionTracker
from .onboard import warning,retreat,probe,risk,simplify
from .path_metrics import path_length

ARMS=('branch_retreat','paper_probe_retreat','paper_probe_llm')


def execute(world,seed,arm,rrt_samples=384,wall_s=400.,proposer=None,max_events=12,
            fit_model=None,initial_route=None,accept_branch=None,max_proposer_calls=None,frame_period=.5):
    if arm not in ARMS:raise ValueError('unknown arm')
    settings=replace(SamplingSettings(),rrt_samples=rrt_samples,main_slow_speed=1.5)
    connector=GridConnector();reference=reference_link().reference
    tracker=MissionTracker(MissionRules(reference=reference,objective='distance_power'))
    fit_model=fit if fit_model is None else fit_model
    motion=Trajectory([[10.,50.]],5.,3.,0.);intended=deepcopy(NOMINAL if initial_route is None else initial_route)
    observations=[];history=[];executed=[];events=[];controls=[];frames=[];validations=[];notifications=[];warning_events=[]
    model=fit_model([],0.);detector=EventWarningDetector();now=0.;next_sample=0.;next_frame=0.;proposer_calls=0
    mode='task';task=None;replan=True;need_recovery=False;deferred_abort=None;failure=None;probes=0
    start=time.perf_counter();last_info=None;advisory_latched=False
    display_xy=np.array([[x,y] for y in np.arange(0.,101.,2.) for x in np.arange(0.,121.,2.)])

    def log(kind,**facts):controls.append(dict(t=now,kind=kind,**facts))
    def shot():
        xy,speed,_=motion.state(now)
        mu,sd,code=model.predict(display_xy,np.full(len(display_xy),now))
        frames.append(dict(t=now,xy=xy,speed_mps=speed,mode=mode,route=motion.suffix(now),
            flown_m=tracker.distance_m,received_observation_ids=[x['id'] for x in observations],
            truth_grid=world.truth(display_xy,now).tolist(),sources=world.source_positions_for_evaluation(now),
            gp=dict(dbm=mu.tolist(),std=sd.tolist(),support=(code<2).tolist()),
            active_probe=deepcopy(task),actual_margin_db=tracker.last_margin_db,
            actual_SINR_db=reference_link().sinr_from_margin(tracker.last_margin_db)))
    try:
        initial=reference.to_margin(world.truth([10.,50.],0.))
        tracker.observe_executed(0.,[10.,50.],initial)
        executed.append(dict(t=0.,xy=[10.,50.],speed_mps=0.,mode=mode,private_margin_db=initial))
        while tracker.reason is None and now<=90.:
            if time.perf_counter()-start>wall_s:raise TimeoutError('onboard arm wall budget')
            xy,speed,_=motion.state(now);local=None;fresh=False
            if now>=next_sample-1e-8:
                slot=int(round(next_sample));next_sample+=1.;fresh=True
                mean,sd,code=model.predict([xy],[now])
                local=float(reference.to_margin(world.truth(xy,now))+
                    np.random.default_rng(np.random.SeedSequence([seed,slot,905])).normal())
                validations.append(dict(t=now,xy=xy,frozen_before_new_point=True,issued_s=model.now,
                    mean_db=float(mean[0]+70.),std_db=float(math.sqrt(sd[0]**2+1.)),
                    supported=bool(code[0]<2),actual_noisy_margin_db=local))
                observations.append(dict(id=f'O{slot:03d}',t=now,xy=xy,margin_db=local,received_s=now))
                history.append(dict(position_m=xy,time_seconds=now,interference_dbm=local-70.))
                model=fit_model(history,now)
                # A target is completed only by a real on-site sensor tick.
                if task is not None and math.dist(xy,task['target'])<.1 and now>=motion.end_s-1e-8:
                    log('probe_completed',probe_id=task['id'],observation_id=observations[-1]['id'])
                    intended=deepcopy(task['tail']);motion=Trajectory(intended,5.,3.,now)
                    task=None;mode='task'
                current_route=[xy,*intended[1:]] if mode!='task' else motion.suffix(now)
                if len(current_route)<2:current_route=[xy,[110.,50.]]
                surprise=None
                if len(observations)>1:
                    v=validations[-1]
                    surprise=dict(t=now,issued_s=v['issued_s'],gp_mean=v['mean_db']-70.,
                        gp_std=v['std_db'],gp_supported=v['supported'],xy=xy)
                alert=detector.evaluate(history,now,current_route,posterior=model,forecast=surprise)
                warning_events.append(dict(alert,route=deepcopy(current_route),input_observation_ids=[o['id'] for o in observations]))
                if alert['event'] and mode=='task':replan=True
            guard=warning(model,motion,now,local)
            if guard['advisory'] and mode=='task':
                if motion.speed>1.5:
                    prefix,initial_speed,limit=motion.continuation(now)
                    suffix=motion.suffix(now)
                    # Preserve the stopping point before adopting a lower cap.
                    motion=Trajectory(prefix+suffix[1:],1.5,3.,now,initial_speed,limit)
                    log('advisory_slowdown',trigger=guard,speed_cap_mps=1.5)
                if not advisory_latched:replan=True
                advisory_latched=True
            elif fresh:advisory_latched=False
            if guard['event'] and mode not in ('retreat','brake_abort','protect_hold'):
                if task is not None:log('probe_cancelled',probe_id=task['id'],reason='onboard_retreat');task=None
                selected,audit=retreat(model,motion,[dict(xy=p['xy']) for p in executed],now,tracker.distance_m,connector,rolling=True)
                before=motion
                if mode=='task':intended=before.suffix(now)
                prefix,initial_speed,limit=before.continuation(now)
                log('onboard_retreat',trigger=guard,selected=selected,audit=audit,
                    input_observation_ids=[o['id'] for o in observations],reaction_delay_s=0.)
                notifications.append(dict(t=now,type='onboard_override',trigger=guard,
                    action='brake_then_reverse' if selected else 'brake_and_abort',
                    evidence_observation_ids=[o['id'] for o in observations],LLM_delivered=False,
                    reason='controller acts immediately; notification for next decision packet'))
                if selected:
                    motion=Trajectory(selected['route'],5.,3.,now,initial_speed,limit);mode='retreat'
                else:
                    from .cooperative_control import braking_motion
                    motion=braking_motion(before,now,3.);mode='brake_abort';deferred_abort=motion.end_s
                replan=False;need_recovery=True
            if mode=='retreat' and fresh and now<motion.end_s-1e-8:
                check=risk(model,motion,now,min(1.,motion.end_s-now))
                if check['unknown'] or check['peak_mean_db']>=0.:
                    from .cooperative_control import braking_motion
                    motion=braking_motion(motion,now,3.);mode='brake_abort';deferred_abort=motion.end_s
                    log('rolling_retreat_brake',risk=check)
            if mode=='brake_abort' and now>=deferred_abort-1e-8:
                mode='protect_hold';log('braking_complete_wait_for_real_sample')
            if mode=='protect_hold' and fresh:
                here=risk(model,motion,now,0.)
                if local is not None and local<-3. and here['current_mean_db']<-3.:
                    mode='task';replan=True;need_recovery=True
                    log('braking_recovery',reading_db=local,risk=here)
                    notifications.append(dict(t=now,type='onboard_braking_recovery',position_m=xy,
                        evidence_observation_ids=[observations[-1]['id']],LLM_delivered=False))
                else:
                    selected,audit=retreat(model,motion,[dict(xy=p['xy']) for p in executed],now,tracker.distance_m,connector,rolling=True)
                    if selected:
                        motion=Trajectory(selected['route'],1.5,3.,now);mode='retreat'
                        log('hold_to_retreat',selected=selected,audit=audit)
            if mode=='retreat' and now>=motion.end_s-1e-8 and fresh:
                here=risk(model,motion,now,0.)
                if local is not None and local<-9. and here['current_mean_db']<-9.:
                    log('retreat_completed',at=xy)
                    notifications.append(dict(t=now,type='retreat_completed',position_m=xy,
                        evidence_observation_ids=[observations[-1]['id']],LLM_delivered=False))
                    # Reconnect only geometry; the public branch operator still
                    # prices/chooses the full route with the current causal GP.
                    options=[]
                    for j in range(1,len(intended)):
                        join=connector.route(xy,intended[j])
                        if join and tracker.distance_m+path_length(join+intended[j+1:])<=125.+1e-8:
                            options.append(join+intended[j+1:])
                    if not options:
                        tracker.terminate('mission_constraint');log('recovery_no_complete_geometry');break
                    intended=min(options,key=path_length);mode='task';replan=True;need_recovery=False
                else:
                    tracker.terminate('mission_constraint');log('retreat_endpoint_not_clear',reading_db=local,risk=here);break
            if replan and mode=='task' and len(events)>=max_events:
                if need_recovery:
                    resumed=[xy,*deepcopy(intended[1:])]
                    if not all(connector.edge(a,b) for a,b in zip(resumed,resumed[1:])):
                        tracker.terminate('mission_constraint');log('committed_suffix_recovery_geometry_failed');break
                    motion=Trajectory(resumed,1.5,3.,now);need_recovery=False
                log('branch_budget_keep_committed',reason='search quota exhausted; continue last complete route, sensing and protection remain active')
                replan=False
            if replan and mode=='task':
                incumbent=motion.suffix(now) if motion.duration>0 and not need_recovery else intended
                if need_recovery:incumbent=[xy,*deepcopy(intended[1:])]
                if len(incumbent)<2:incumbent=[xy,*intended[1:]]
                if math.dist(incumbent[-1],[110.,50.])>1e-7:incumbent=[xy,*intended[1:]]
                try:
                    planning_settings=replace(settings,main_speed=1.5,main_slow_speed=1.5) if advisory_latched or need_recovery else settings
                    use_proposer=(proposer is not None and (max_proposer_calls is None or
                                  (now>0. and proposer_calls<max_proposer_calls)))
                    chosen,audit=branch_plan(model,now,xy,incumbent,tracker.distance_m,motion,
                        planning_settings,connector,seed+31*(len(events)+1),
                        nominal_when_not_warned=not advisory_latched and not need_recovery,
                        proposer=(lambda price,prepared,route:proposer(price,prepared,route,deepcopy(observations),deepcopy(notifications))) if use_proposer else None)
                    if use_proposer:proposer_calls+=1
                    if accept_branch is not None:
                        chosen,acceptance=accept_branch(model,now,motion,chosen,audit)
                        audit['complete_route_acceptance']=acceptance
                except ValueError as error:
                    tracker.terminate('mission_constraint');log('branch_infeasible',reason=str(error));break
                prefix,initial_speed,limit=motion.continuation(now)
                intended=deepcopy(chosen['xy']);motion=Trajectory(intended,chosen['speed_mps'],3.,now,initial_speed,limit)
                event=dict(t=now,id=f'B{len(events)+1}',kind='branch_operator',selected=chosen,**audit)
                event['input_observation_ids']=[o['id'] for o in observations]
                event['controller_notifications']=deepcopy(notifications)
                if audit.get('LLM') is not None:
                    for notice in notifications:notice['LLM_delivered']=True
                if arm in ('paper_probe_retreat','paper_probe_llm') and probes<2 and initial_speed<.01:
                    offer,pa=probe(model,now,xy,tracker.distance_m,intended,connector,event['common_window_s'])
                    event['paper_probe']=pa
                    if offer:
                        probes+=1;idx=next(j for j,p in enumerate(offer['complete_route']) if math.dist(p,offer['target'])<1e-8)
                        task=dict(offer,id=f'P{probes}',tail=offer['complete_route'][idx:],issued_s=now)
                        log('probe_committed',probe_id=task['id'],target=task['target'],
                            extra_length_m=task['estimated_extra_length_m'],sample_time_s=task['sample_time_s'])
                        motion=Trajectory(task['prefix'],3.,3.,now);mode='probe'
                events.append(event);replan=False;need_recovery=False
            if now>=next_frame-1e-8:shot();next_frame+=frame_period
            future=round(now+.05,8);newxy,new_speed,_=motion.state(future)
            ok=(connector.geo.free(newxy) and connector.edge(xy,newxy) and
                tracker.distance_m+math.dist(xy,newxy)<=125.+1e-7 and
                100.-future*350./3600.>=15.)
            goal=(mode=='task' and task is None and math.dist(newxy,[110.,50.])<1e-7)
            value=reference.to_margin(world.truth(newxy,future))
            tracker.observe_executed(future,newxy,value,goal_reached=goal,mission_constraints_ok=ok)
            executed.append(dict(t=future,xy=newxy,speed_mps=new_speed,mode=mode,private_margin_db=value))
            now=future
        if tracker.reason is None:tracker.terminate('time_limit')
    except Exception as error:
        failure=dict(type=type(error).__name__,message=str(error),t=now)
        if tracker.reason is None:tracker.terminate('infrastructure_interrupted')
    if not frames or abs(frames[-1]['t']-now)>1e-8:shot()
    metrics=tracker.metrics();metrics.update(stop=tracker.reason,compute_wall_s=time.perf_counter()-start,
        branch_events=len(events),RRT_samples=sum(e['branch_resources']['samples'] for e in events),
        probe_committed=sum(c['kind']=='probe_committed' for c in controls),
        probe_completed=sum(c['kind']=='probe_completed' for c in controls),
        retreat_count=sum(c['kind']=='onboard_retreat' for c in controls),
        natural_measurements=len(observations),LLM_calls=sum(e.get('LLM') is not None for e in events),training=False,
        reverse_x_m=sum(max(0.,a['xy'][0]-b['xy'][0]) for a,b in zip(executed,executed[1:])),
        energy_wh=tracker.time_s*350./3600.)
    return dict(schema='uav.onboard_response.v1',arm=arm,frames=frames,observations=observations,
        prediction_validation=validations,events=events,controls=controls,notifications=notifications,
        warning_events=warning_events,
        executed=executed,metrics=metrics,failure=failure,
        public=dict(start=[10,50],goal=[110,50],bounds=[120,100],grid=dict(cols=61,rows=51,spacing=2),
            obstacles=[[47,41,63,59],[17,44,25,56]]),derived_loss_dbm=reference.loss_threshold_dbm)


def run(run_id,seed):
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{2,63}',run_id):raise ValueError('fresh simple run name required')
    forbidden={701,709,1601,1607,1609,1613,1619,1621}
    for row in read(ROOT/'assets/history/closed_runs.json')['runs']:
        forbidden.update(row.get('eval_seeds',[])+row.get('train_seeds',[]))
    for p in (ROOT/'outputs').glob('*/registration.json'):
        c=read(p).get('contract',{});forbidden.update(c.get('seeds',[]))
        if 'seed' in c:forbidden.add(c['seed'])
    if seed in forbidden or not 0<seed<2**32:raise ValueError('new unsealed seed required')
    out=ROOT/'outputs'/run_id;out.mkdir(exist_ok=False)
    contract=dict(schema='uav.onboard_response.development.v1',run_id=run_id,seed=seed,utc=utc(),
        arms=list(ARMS[:2]),scene='one new synthetic elevated-transmitter response field; no redraw',
        resources=dict(total_wall_s=1200,per_arm_wall_s=400,rrt_samples_per_event=384,
            branch_events=12,probes_per_arm=2,GP='unchanged',sensor_Hz=1,sensor_noise_db=1.,
            flight_height_m=30.,speed_cap_mps=5.,acceleration_mps2=3.,maximum_distance_m=125.,
            maximum_time_s=90.,evidence_bytes=180_000_000,model_calls=0,GPU_s=0,training=False),
        sensing='executed own-position noisy total power only; no truth gradients/source positions',
        control='onboard brake/reverse preempts task and probe; notifications saved, LLM not called',
        pricing='same frozen GP/common window per branch event; short probe risk/dwell separately checked',
        display='same physical risk color scale in both panels/arms; threshold contours, separate branch/probe/retreat colors',
        limitations=['synthetic elevated stationary emitters','no source motion or building propagation',
            'compute pauses simulated clock','point-mass finite acceleration, no yaw/wind model','one development scene'])
    hashes={}
    for p in [ROOT/'run.py',ROOT/'AGENTS.md',ROOT/'requirements.txt',ROOT/'docs/onboard_response_trial.md',
        *sorted((ROOT/'src/uav_em').glob('*.py')),*sorted((ROOT/'tests').glob('*.py'))]:
        name=str(p.relative_to(ROOT));b=p.read_bytes();hashes[name]=digest(b)
        q=out/'frozen_source'/name;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(b)
    write(out/'registration.json',dict(contract=contract,implementation=hashes))
    from .radio_world import response_specification,RadioWorld
    from .onboard_replay import export
    spec=response_specification(run_id,seed);write(out/'private_scenario.json',spec)
    records=[];error=None;began=time.perf_counter()
    try:
        for arm in ARMS[:2]:
            record=execute(RadioWorld(spec),seed,arm);records.append(record)
            write(out/'flights'/(arm+'.json'),record);export(record,out/(arm+'.gif'))
            print(arm,record['metrics'],record['failure'],flush=True)
            if time.perf_counter()-began>1200:raise TimeoutError('total experiment budget')
            if sum(p.stat().st_size for p in out.rglob('*') if p.is_file())>180_000_000:raise RuntimeError('evidence cap')
        write(out/'results.json',dict(arms={r['arm']:r['metrics'] for r in records},failures={r['arm']:r['failure'] for r in records}))
        for name,s in hashes.items():
            if digest((ROOT/name).read_bytes())!=s:raise RuntimeError('source changed during run: '+name)
        from .onboard_audit import deliver
        deliver(out,records)
    except BaseException as exc:error=dict(type=type(exc).__name__,message=str(exc));raise
    finally:write(out/'closed.json',dict(utc=utc(),error=error,recorded=len(records)))
    return out
