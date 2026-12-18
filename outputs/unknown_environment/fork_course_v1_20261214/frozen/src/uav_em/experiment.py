"""One experiment runner: GP warning -> source control -> world -> nodes -> route."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import json,math,time,zlib
import numpy as np
from . import gp_pricing as gp
from . import source_search as source
from . import world_planner as core
from . import branch_operator as graph
from . import planner as semantic
from .decision import _canonical_worlds
from .power import canonical_history
from .mission import NOMINAL,geometry,settings,legal,fit,menu_routes
from .outcome import MissionTracker,MissionRules
from .link import SINRLink
from .scenarios import LocalWorld,scene_specifications
from .io import digest,read,write,utc,atomic,locked_file
LABELS={"numeric_gp":"强数值GP","numeric_world":"强数值world","llm":"4B主线"}
OUT=None;SCENES=();LIMITS={};LINK=None;REFERENCE=None;SPECS={}
FORECAST_ENABLED=False
PLANNER_MODE='full'  # Closed training protocols retain their original default.
NUMERIC_NODE_POLICY='cover'

def world_for(scene):
    if SPECS[scene].get('scenario_family')=='paper_pathloss_gudmundson_dynamic_power_v1':
        from .radio_world import RadioWorld
        return RadioWorld(SPECS[scene])
    return LocalWorld(SPECS[scene])
def public_scene():
    return dict(start=[10,50],goal=[110,50],bounds=[120,100],obstacles=[[47,41,63,59],[17,44,25,56]],grid=dict(cols=31,rows=26,spacing=4),labels=LABELS)
def evaluate_prediction(model,worlds,point,clock,version):
    if worlds:raise ValueError('GP forecast expects no source-derived measurements')
    mean,std,support=model.predict([point],[clock])
    result=dict(t=clock,issued_s=model.now,lead_s=clock-model.now,version=version,gp_mean=float(mean[0]),gp_std=float(math.sqrt(std[0]**2+1.)),gp_supported=bool(support[0]<2))
    result['prediction_sha256']=digest(result)
    return result
def start():
    if (OUT/'closed.json').exists():raise RuntimeError('mainline budget closed')
    if (OUT/'gpu/fault_stop.json').exists():raise RuntimeError('mainline owned service stopped')
    if not (OUT/'started.json').exists():write(OUT/'started.json',dict(utc=utc(),unix=time.time()))
    if time.time()-read(OUT/'started.json')['unix']>LIMITS['wall_s']:raise RuntimeError('mainline total wall exhausted')
    if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>LIMITS['evidence_bytes']:raise RuntimeError('mainline evidence resource exhausted')


def spend(**amounts):
    with locked_file(OUT/'resource_ledger.json') as f:
        f.seek(0);raw=f.read();values=json.loads(raw) if raw else {}
        for k,v in amounts.items():
            if k not in LIMITS or v<0 or values.get(k,0)+v>LIMITS[k]:raise RuntimeError('mainline resource exhausted: '+k)
        for k,v in amounts.items():values[k]=values.get(k,0)+v
        f.seek(0);f.truncate();json.dump(values,f);f.flush()


def seed(scene,version):
    if SPECS.get(scene,{}).get('scenario_family') in ('synthetic_dynamic_v1_not_ray_tracing','paper_pathloss_gudmundson_dynamic_power_v1'):
        return int(SPECS[scene]['seed'])+31*version
    return 1230317+zlib.adler32(scene.encode())%1000000+31*version


def preflight():
    start();write(OUT/'preflight_claim.json',dict(utc=utc()))
    reports=[];xy=geometry().grid().reshape(-1,2)
    lens=np.linalg.norm(xy-[10,50],axis=1)+np.linalg.norm(xy-[110,50],axis=1)<=125.
    for scene in SCENES:
        world=world_for(scene);coverage=[]
        for t in (0.,10.,20.):
            spend(truth_receivers=len(xy));db=world.truth(xy,t)
            coverage.append(dict(t=t,high_fraction=float((db>=-80.).mean()),
                                 high_lens=float((db[lens]>=-80.).mean()),outage_fraction=float(np.mean(LINK.outage(db)))))
        routes=[r for r in menu_routes([10.,50.],NOMINAL) if legal(r,[10.,50.],0.,0.)]
        clear=0
        for r in routes:
            points,t,w=gp.receivers(r,0.,step=.05);spend(truth_receivers=len(t))
            clear+=not any(LINK.outage(world.truth(p,float(c))) for p,c in zip(points,t))
        reports.append(dict(scene=scene,coverage=coverage,geometric_routes=len(routes),SINR_clear_menu_routes=clear,
            accepted=clear>=1 and all(c['high_fraction']<=.35 and c['high_lens']<=.5 for c in coverage)))
    write(OUT/'environment_preflight.json',dict(scenes=reports,all_accepted=all(r['accepted'] for r in reports),algorithm_winner_used=False))
    if not all(r['accepted'] for r in reports):raise RuntimeError('fixed mainline scene acceptance failed; no retuning')


def add_link_facts(messages):
    messages=deepcopy(messages);payload=json.loads(messages[-1]['content']);public=payload['public']
    public['link']=LINK.public_contract()
    for point in public.get('observations',public.get('history',[])):
        if isinstance(point,dict):
            if 'interference_margin_db' in point:point['observed_SINR_db']=LINK.sinr_from_margin(point['interference_margin_db'])
            elif 'interference_dbm' in point:point['observed_SINR_db']=LINK.sinr_db(point['interference_dbm'])
    for row in public.get('rows',[]):
        row['SINR_at_GP_mean_peak_I_db']=LINK.sinr_from_margin(row['GP_common_peak_margin_db'])
    messages[0]['content']+=' 已知链路约定采用SINR=S/(I+N)，功率先在线性域相加。实际SINR低于0dB即失联并无法到达；公开SINR是由当时带噪点测/模型值推导，不是前方实测。'
    messages[-1]['content']=json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    return messages


def actor_for(key,deadline):
    raise RuntimeError('Model actor must be provided by the registered learning run')


def flight(scene,arm,*,posterior_factory=None,numeric_modifier=None):
    start();key=scene+'_'+arm;began=time.perf_counter();world=world_for(scene)
    regression=False;llm=arm=='llm'
    if posterior_factory is not None and arm not in ('numeric_gp','ordinary_kriging'):
        raise ValueError('posterior injection is restricted to registered numerical comparisons')
    fit_posterior=posterior_factory or fit
    if numeric_modifier is not None and arm!='paper_information':
        raise ValueError('information adaptation requires its registered numerical arm')
    tracker=MissionTracker(MissionRules(reference=REFERENCE,objective='distance_power',reward_scale=500.));history=[];observations=[];events=[];frames=[];warnings=[];forecasts=[]
    executed=[];prediction_validation=[]
    detector=core.WarningDetector();route=deepcopy(NOMINAL);position=route[0];now=flown=0.;stop=None;failure=None;pending=None;elapsed_inference=0.
    minimum_sinr=math.inf;monitor_count=0;observed_loss=False
    def budget():
        start()
        if time.perf_counter()-began>LIMITS['flight_s']:raise RuntimeError('mainline flight wall exhausted')
    def frame(measured):
        grid=geometry().grid().reshape(-1,2);spend(truth_receivers=len(grid)+1)
        mu,sd,code=fit_posterior(canonical_history(history,REFERENCE),now).predict(grid,np.full(len(grid),now))
        actual=float(world.truth(position,now))
        return dict(t=now,xy=list(position),flown_m=flown,measured_dbm=measured,
            truth_dbm=actual,truth_grid=world.truth(grid,now).tolist(),
            sources=world.source_positions_for_evaluation(now),gp=dict(dbm=mu.tolist(),std=sd.tolist(),support=(code<2).tolist()),
            actual_SINR_db=LINK.sinr_db(actual))
    def checkpoint():
        atomic(OUT/'checkpoints'/(key+'.json'),dict(scene=scene,arm=arm,now=now,position=position,flown=flown,
            observations=observations,relative_history=history,events=events,frames=frames,warnings=warnings,forecasts=forecasts,
            pending=pending,route=route,tracker=dict(time_s=tracker.time_s,I=tracker.interference_I,reason=tracker.reason),
            rng_state=world.random.bit_generator.state,compute_s=time.perf_counter()-began))
    try:
        spend(truth_receivers=1);initial=float(world.truth(position,0.));minimum_sinr=LINK.sinr_db(initial)
        tracker.observe_executed(0.,position,REFERENCE.to_margin(initial));observed_loss=LINK.outage(initial)
        executed.append(dict(t=0.,xy=list(position),private_margin_db=REFERENCE.to_margin(initial)))
        while True:
            budget();arrived=math.dist(position,[110.,50.])<1e-8
            if tracker.reason is not None and not regression:
                stop=tracker.reason;frames.append(frame(None));break
            natural=abs(now-round(now))<1e-8 or arrived
            measured=None
            if natural:
                old_model=None
                if events and events[-1]['adaptive_worlds']:
                    old_model=events[-1]['adaptive_worlds'][0]['model']
                    power=source.evaluate_world(old_model,[position],'power_mean',times=[now])[0]
                    forecast=dict(t=now,issued_s=old_model['issued_s'],version=events[-1]['version'],xy=list(position),
                        old_tree_dbm=float(10*np.log10(power)-80),old_static_tree_dbm=float(10*np.log10(source.evaluate_world(old_model,[position],'power_mean')[0])-80),
                        old_ellipse_dbm=float(source.old.predict(old_model['parameters'],[position])[0,0]),
                        frozen_before_new_observation=True,prediction_kind='future_conditional' if old_model.get('forecast') else 'static_spatial')
                else:forecast=None
                surprise=evaluate_prediction(fit_posterior(canonical_history(history,REFERENCE),observations[-1]['time_seconds']),[],position,now,len(observations)) if observations else None
                spend(sensor_draws=1,truth_receivers=1);reading=world.observe(position,now);measured=float(reading.interference_dbm)
                record=dict(position_m=list(position),time_seconds=now,interference_dbm=measured);observations.append(record)
                history.append(dict(position_m=list(position),time_seconds=now,interference_margin_db=REFERENCE.to_margin(measured)))
                if forecast:forecasts.append(dict(forecast,measured_dbm=REFERENCE.to_canonical(REFERENCE.to_margin(measured)),physical_measured_dbm=measured))
                if surprise:
                    surprise.update(measured_dbm=REFERENCE.to_canonical(REFERENCE.to_margin(measured)),xy=list(position))
                    prediction_validation.append(dict(surprise,frozen_before_new_observation=True))
                if not arrived:
                    warning=detector.evaluate(canonical_history(history,REFERENCE),now,route,posterior=fit_posterior(canonical_history(history,REFERENCE),now),forecast=surprise,
                        worlds=events[-1]['adaptive_worlds'] if events and (not llm or PLANNER_MODE=='full') else ())
                    warnings.append(warning)
                    if warning['event']:
                        version=len(events)+1;event_key=f'{key}_v{version:03d}';pending=dict(now=now,position=position,warning=warning,key=event_key)
                        frames.append(frame(measured));checkpoint();event_began=time.perf_counter();deadline=min(began+LIMITS['flight_s'],event_began+LIMITS['event_s'])
                        if arm=='llm':
                            warm=[]
                            if events:
                                from .power import margin_genomes
                                warm=[margin_genomes(w['model']['parameters'],REFERENCE).tolist() for w in events[-1]['adaptive_worlds']]
                            plan=semantic.plan_event(history,now,position,flown,route,warning,actor_for(event_key,deadline),
                                seed=seed(scene,version),reference=REFERENCE,warm_parameters=warm,charge=spend,deadline=deadline,
                                persist=lambda evidence:atomic(OUT/'event_progress'/(event_key+'.json'),dict(evidence=evidence)),
                                forecast_enabled=FORECAST_ENABLED,mode=PLANNER_MODE)
                            plan['adaptive_worlds']=_canonical_worlds(plan['source_model'],REFERENCE)
                        else:plan=numeric_plan(canonical_history(history,REFERENCE),now,position,flown,route,warning,scene,version,arm,
                            events[-1]['adaptive_worlds'] if events else [],deadline,
                            posterior=fit_posterior(canonical_history(history,REFERENCE),now) if posterior_factory is not None else None)
                        if numeric_modifier is not None:
                            plan=numeric_modifier(plan,canonical_history(history,REFERENCE),now,position,flown,route,scene,version,deadline)
                        if time.perf_counter()>deadline:raise RuntimeError('mainline event wall exhausted after model/tool work')
                        if not legal(plan['route'],position,now,flown):raise RuntimeError('selected full path illegal')
                        nodes=[n for n in plan['graph']['nodes'] if n['id'] not in ('C','G')]
                        event=dict(t=now,version=version,state=dict(position_m=list(position),flown_m=flown),incumbent_m=deepcopy(route),
                            history_sha256=digest(observations),relative_history_sha256=digest(history),warning=warning,
                            candidates=plan['candidates'],selected=plan['selection']['route_id'],selection=plan['selection'],
                            selected_by=plan.get('selected_by','llm' if llm else 'numerical'),
                            nodes_proposed_by='llm' if llm else 'numerical',planner_mode=PLANNER_MODE if llm else arm,
                            source_worlds_used_for_routing=plan.get('source_worlds_used_for_routing',arm=='numeric_world'),
                            graph=plan['graph'],searches=plan['searches'],resources=plan['resources'],
                            proposal=dict(branches=[dict(id=n['id'],waypoints_m=[n['xy']],origin=n['origin']) for n in nodes],node_decision=plan['node_decision']),
                            source_control=plan['source'],adaptive_worlds=plan['adaptive_worlds'],worlds=[],evidence=plan['evidence'],
                            selection_public=plan['selection_public'],event_wall_s=time.perf_counter()-event_began,
                            no_numerical_model_fallback=True,common_window_s=plan['candidates'][0]['common_window_s'])
                        if 'information_decision' in plan:event['information_decision']=plan['information_decision']
                        write(OUT/'events'/(event_key+'.json'),event);events.append(event);route=deepcopy(plan['route']);pending=None
                        frames.pop()  # Same-time snapshot now carries the executed model decision.
            frames.append(frame(measured));checkpoint()
            if arrived:stop='arrived';break
            while len(route)>2 and math.dist(position,route[1])<1e-8:route=[position,*route[2:]]
            if not legal(route,position,now,flown):raise RuntimeError('current suffix violates mission constraints')
            distance=math.dist(position,route[1]);duration=min(distance/5.,math.floor(now+1e-8)+1-now)
            target=(np.asarray(position)+(np.asarray(route[1])-position)*(5*duration/distance)).tolist()
            count=max(1,math.ceil(duration/.05));origin=np.asarray(position);t0=now
            for j in range(1,count+1):
                budget();phase=j/count;point=(origin+phase*(np.asarray(target)-origin)).tolist();clock=t0+phase*duration
                spend(truth_receivers=1);actual=float(world.truth(point,clock));sinr=LINK.sinr_db(actual);minimum_sinr=min(minimum_sinr,sinr);monitor_count+=1
                observed_loss=observed_loss or LINK.outage(actual)
                is_goal=math.dist(point,[110.,50.])<1e-8
                if regression:
                    dt=clock-tracker.time_s;power=REFERENCE.exposure_power(REFERENCE.to_margin(actual))
                    previous=REFERENCE.exposure_power(tracker.last_margin_db)
                    tracker.interference_I+=dt*.5*(previous+power);tracker.time_s=clock;tracker.last_margin_db=REFERENCE.to_margin(actual);tracker.last_position_m=point
                else:tracker.observe_executed(clock,point,REFERENCE.to_margin(actual),goal_reached=is_goal,
                                               mission_constraints_ok=clock<=90. and flown+5*(clock-now)<=125.+1e-7)
                executed.append(dict(t=float(clock),xy=list(point),private_margin_db=REFERENCE.to_margin(actual)))
                flown+=5*(clock-now);now=float(clock);position=point
                if tracker.reason is not None and not regression:break
            remaining=route[2:] if math.dist(position,route[1])<1e-8 else route[1:]
            route=[list(position),*remaining]
            if abs(now-round(now))<1e-8:now=float(round(now))
    except Exception as exc:
        failure=dict(type=type(exc).__name__,message=str(exc),t=now,numerical_model_fallback=False)
        if isinstance(exc,semantic.IncompleteRelativePlan):
            atomic(OUT/'partial_evidence'/(key+'.json'),dict(evidence=exc.evidence))
        infrastructure=not llm or getattr(exc,'infrastructure',False)
        stop='resource_or_tool_failure' if infrastructure else 'policy_incomplete'
        if not regression and tracker.reason is None:tracker.terminate('infrastructure_interrupted' if infrastructure else 'policy_invalid')
        if not frames or abs(frames[-1]['t']-now)>1e-8:frames.append(frame(None))
    complete=stop=='arrived';J=now+tracker.interference_I
    metrics=dict(T=now,I=tracker.interference_I,T_plus_I=J,length_m=flown,cap_m=125.,stop=stop,partial=not complete,
        legal=complete,arrived=complete,full_T_plus_I=J if complete else None,prefix_T_plus_I=None if complete else J,
        operational_SINR_outage_enforced=not regression,regression_only=regression,monitored_minimum_SINR_db=minimum_sinr,
        monitored_outage_occurred=observed_loss,link_lost=stop=='link_lost',SINR_monitor_points=monitor_count,
        gp_warning_events=sum(w['event'] for w in warnings),completed_plans=len(events),compute_wall_s=time.perf_counter()-began,
        energy_used_wh=now*350/3600,llm_participation='complete' if llm and failure is None else 'incomplete' if llm else 'not_applicable_numeric',
        planner_mode=PLANNER_MODE if llm else arm,route_selection_owner='llm' if llm and PLANNER_MODE=='full' else 'numerical',
        reward=None if regression else tracker.metrics()['reward'])
    metrics.update({k:v for k,v in tracker.metrics().items() if k in (
        'length_m','power_integral_ds_m','L_plus_power_ds','full_L_plus_power_ds',
        'prefix_L_plus_power_ds','primary_objective')})
    metrics.update(graph.turns([f['xy'] for f in frames]))
    record=dict(case=scene,arm=arm,public=public_scene(),frames=frames,observations=observations,relative_observations=history,
        events=events,warnings=warnings,source_forecasts=forecasts,metrics=metrics,failure=failure,
        executed=executed,prediction_validation=prediction_validation,
        unfinished_event=pending,elapsed_wall_s=time.perf_counter()-began,link=asdict(LINK),derived_loss_dbm=LINK.interference_limit_dbm)
    if posterior_factory is not None:
        record['estimator_label']='ORDINARY KRIGING' if arm=='ordinary_kriging' else 'FIXED-MEAN GP / SIMPLE KRIGING'
    if numeric_modifier is not None:record['estimator_label']='GP + PAPER INFORMATION DETOUR'
    write(OUT/'flights'/(key+'.json'),record);return record

def numeric_plan(h,now,position,flown,incumbent,warning,scene,version,arm,previous_worlds,deadline,*,posterior=None):
    price=core.WorldPricing(h,now,position,flown,incumbent,deadline=deadline,posterior=posterior);worlds=[];control=None
    if arm=='numeric_world':
        warm=[w['model']['parameters'] for w in previous_worlds]
        spend(source_evaluations=288,source_GP_points=81)
        checkpoint=source.burnin(h,price.model,now,seed(scene,version),None,warm)
        spend(source_evaluations=512,source_GP_points=81)
        control=source.finish(checkpoint,price.model,seed(scene,version),None)
        for w in control['worlds']:
            spend(source_GP_points=1089)
            model=source.adaptive_world(w['parameters'],price.model,now,incumbent,'boundary')
            worlds.append(dict(id=w['id'],fitness=w['fitness'],model=model))
        if FORECAST_ENABLED:
            from .forecast import attach
            worlds=attach(worlds,h,now,spend)
        price=core.WorldPricing(h,now,position,flown,incumbent,worlds=worlds,deadline=deadline)
    prepared=core.prepare(price,incumbent,worlds)
    if NUMERIC_NODE_POLICY not in ('cover','all_offered'):
        raise ValueError('numeric node policy must be explicit')
    ids=[n['id'] for n in prepared['nodes']] if NUMERIC_NODE_POLICY=='all_offered' else graph.cover(prepared['nodes'])
    nodes=dict(schema_valid=True,node_ids=ids,new_nodes=[],numeric=True,node_policy=NUMERIC_NODE_POLICY)
    built=graph.build_graph(price,incumbent,prepared,nodes,seed=seed(scene,version),optimized=True)
    core.enrich(price,built,h)
    selected=dict(schema_valid=True,route_id=built['numeric_risk_best'])
    return dict(candidates=built['candidates'],graph=built['graph'],searches=built['searches'],resources=built['resources'],local_repairs=built['local_repairs'],node_decision=nodes,selection=selected,evidence=[],source=control,adaptive_worlds=worlds,selection_public=core.selection_public(price,built),route=next(r['xy'] for r in built['candidates'] if r['id']==selected['route_id']))
