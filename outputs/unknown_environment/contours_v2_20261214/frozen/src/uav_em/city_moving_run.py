"""One fixed moving-source stress case; three matched classical A* policies."""
from pathlib import Path
import csv
import math
import shutil
import time
import numpy as np
from .io import ROOT,read,write,atomic,digest,utc
from .city_visible_dynamics import VisibleDynamicRisk
from .city_moving_source import MovingSourceRisk
from .city_search_methods import search,validate_path
from .city_llm_comparison import fees,verify_flight
from .city_replan_trigger import evaluate_route_change

SOURCE_RUN='city_visual_refinement_v2a_20261210'
CASES=['development','validation']
METHODS=['snapshot_once','snapshot_periodic','snapshot_event']
LABELS=dict(snapshot_once='Snapshot A* / one initial search',snapshot_periodic='Snapshot A* / periodic 10s',
            snapshot_event='Snapshot A* / remaining-route event')
FILES=['run.py','requirements.txt','src/uav_em/cli.py','AGENTS.md','docs/city_environment_contract.md',
       'docs/city_moving_source_trial.md','src/uav_em/city_moving_run.py','src/uav_em/city_moving_source.py',
       'src/uav_em/city_visible_dynamics.py','src/uav_em/city_paper_dynamics.py','src/uav_em/city_risk_dynamics.py',
       'src/uav_em/city_search_methods.py','src/uav_em/city_llm_comparison.py','src/uav_em/city_replan_trigger.py',
       'src/uav_em/city_comparison_replay.py','src/uav_em/dynamic_city_replay.py',
       'tests/test_city_moving_source.py','tests/test_city_moving_run.py']


def make_source(reference_path,scale):
    path=np.asarray(reference_path,dtype=float)
    if path.ndim!=2 or path.shape[1]!=3 or len(path)<3:raise ValueError('complete reference path required')
    k=(len(path)-1)//2
    tangent=path[min(k+8,len(path)-1)]-path[max(k-8,0)]
    if np.linalg.norm(tangent[:2])==0:tangent=path[-1]-path[0]
    if np.linalg.norm(tangent[:2])==0:raise ValueError('horizontal reference direction required')
    normal=np.array([-tangent[1],tangent[0],0.])/np.linalg.norm(tangent[:2])
    velocity=.2*normal;cross=path[k]
    return dict(center0=(cross-velocity*k).tolist(),velocity_voxels_s=velocity.tolist(),
                radius_voxels=5.,intensity=float(1.1*scale),t_start=0.,
                crossing_point=cross.tolist(),crossing_time_s=float(k),
                normalized_peak=1.1,speed_m_s=1.,construction='fixed midpoint of saved pre-source strong_event reference path',
                stress_case=True,real_time_uav_following=False)


def execute(occupancy,start,goal,world,method,deadline):
    if method not in METHODS:raise ValueError('unknown method')
    start=tuple(int(v) for v in start);goal=tuple(int(v) for v in goal)
    began=time.monotonic();step=0;position=start;total=0.;plans=[];checks=[];active=None;replan=True
    check_wall=0.;failure=None
    trajectory=[dict(step=0,time_s=0.,voxel=list(position),risk=float(world.points(np.array([position]),0)[0]),transition_cost=0.,cumulative_cost=0.)]
    try:
        while position!=goal and step<400:
            if time.monotonic()>deadline:failure='flight_wall_budget';break
            if replan:
                plan_start=time.monotonic();snapshot=world.field(step);costs=fees(snapshot)
                result=search(occupancy,costs,position,goal,deadline=min(deadline,time.monotonic()+30))
                result={k:None if isinstance(v,float) and not math.isfinite(v) else v for k,v in result.items()}
                active=dict(**result,step=step,time_s=float(step),planning_field_sha256=digest(snapshot.tobytes()),
                            forecast_eta_proxy=False,committed_prefix=[list(position)],
                            adopted_snapshot_risk=(world.points(np.array(result['path']),step).tolist() if result['success'] else None),
                            wall_s=time.monotonic()-plan_start)
                plans.append(active)
                if time.monotonic()>deadline:failure='flight_wall_budget_after_search';break
                if not result['success']:failure=result['failure_reason'];break
                validate_path(occupancy,costs,result['path'],position,goal)
                replan=False
            elapsed=step-active['step']
            if elapsed+1>=len(active['path']):failure='adopted_path_exhausted';break
            nxt=tuple(active['path'][elapsed+1])
            if occupancy[nxt] or sum(abs(a-b) for a,b in zip(nxt,position))!=1:failure='illegal_move';break
            position=nxt;step+=1
            risk=float(world.points(np.array([position]),step)[0]);fee=float(fees(risk));total+=fee
            trajectory.append(dict(step=step,time_s=float(step),voxel=list(position),risk=risk,
                                   transition_cost=fee,cumulative_cost=total))
            active['committed_prefix'].append(list(position))
            if position==goal:break
            if method=='snapshot_periodic':replan=(step-active['step'])>=10
            elif method=='snapshot_event' and step%5==0:
                check_start=time.monotonic();elapsed=step-active['step']
                suffix=np.asarray(active['path'][elapsed+1:],dtype=int).reshape(-1,3)
                event=evaluate_route_change(world.points(suffix,step),active['adopted_snapshot_risk'][elapsed+1:],elapsed)
                event.update(step=step,time_s=float(step),plan_step=active['step']);checks.append(event)
                replan=event['should_replan'];check_wall+=time.monotonic()-check_start
    except Exception as exc:failure='execution_exception:'+repr(exc)
    return dict(method=method,label=LABELS[method],planner=LABELS[method],
                trigger_policy=dict(label={'snapshot_once':'one initial search only','snapshot_periodic':'periodic 10s',
                                           'snapshot_event':'route event / check5s / cooldown15s'}[method]),
                success=position==goal,failure_reason=None if position==goal else failure or 'maximum_400_steps',
                trajectory=trajectory,plans=plans,check_events=checks,steps=step,flight_steps=step,flight_seconds=float(step),
                distance_m=5.*step,path_cost=total,electromagnetic_cost=total-step,
                planning_calls=len(plans),search_calls=len(plans),replanning_calls=max(0,len(plans)-1),
                expanded_nodes=sum(p['expanded_nodes'] for p in plans),
                planner_runtime_s=sum(p['runtime'] for p in plans),
                planning_pipeline_s=sum(p['wall_s'] for p in plans)+check_wall,
                trigger_check_s=check_wall,execution_wall_s=time.monotonic()-began,
                llm_calls=0,information='same globally available dynamic formula; solver uses current snapshots only')


def _base(model):
    return VisibleDynamicRisk(model['shape'],model['components'],model['schedules'],model['scale'])


def load(folder):
    model=read(Path(folder)/'risk_model.json')
    return MovingSourceRisk(_base(model['base_model']),model['source'])


def run(run_id):
    if not run_id or Path(run_id).name!=run_id:raise ValueError('single directory name required')
    out=ROOT/'outputs'/run_id;out.mkdir(exist_ok=False);source=ROOT/'outputs'/SOURCE_RUN
    hashes={}
    for name in FILES:
        target=out/'frozen_source'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,target);hashes[name]=digest((ROOT/name).read_bytes())
    registration=dict(schema='uav.one_moving_source.classical.v1',utc=utc(),source_run=SOURCE_RUN,
                      contract='docs/city_moving_source_trial.md',cases=CASES,methods=METHODS,
                      source_sigma_voxels=5,source_speed_m_s=1.,source_normalized_peak=1.1,
                      source_construction='frozen public pre-source reference path midpoint and tangent',
                      numerical_budget_s=600,per_flight_budget_s=60,render_budget_s=600,
                      llm_calls=0,training=False,gpu=False,frozen_sha256=hashes,
                      source_sha256={str((source/c/name).relative_to(ROOT)):digest((source/c/name).read_bytes())
                                     for c in CASES for name in ['scene.npz','risk_model.json','strong_event.json']})
    write(out/'registration.json',registration);began=time.monotonic();metrics=[]
    for case in CASES:
        folder=out/case;folder.mkdir();original=source/case;model=read(original/'risk_model.json')
        with np.load(original/'scene.npz') as scene:
            occupancy=scene['occupancy'];start=tuple(int(v) for v in scene['start']);goal=tuple(int(v) for v in scene['goal']);base0=scene['risk_t0']
        occupancy.flags.writeable=False;geometry_sha=digest(occupancy.tobytes())
        reference=read(original/'strong_event.json');path=[r['voxel'] for r in reference['trajectory']]
        spec=make_source(path,model['scale']);base=_base(model);world=MovingSourceRisk(base,spec)
        assert np.array_equal(base.field(0),base0)
        np.savez_compressed(folder/'scene.npz',occupancy=occupancy,start=start,goal=goal,risk_t0=world.field(0),voxel_m=5.)
        write(folder/'risk_model.json',dict(kind='single_constant_velocity_added',base_model=model,source=spec,
              base_model_sha256=digest(model),base_t0_author_equivalence_preserved=True,
              total_t0_author_equivalent=False,geometry_sha256=geometry_sha,metadata=world.dynamics_metadata()))
        write(folder/'reference_path.json',dict(source_file=str((original/'strong_event.json').relative_to(ROOT)),
              source_sha256=digest((original/'strong_event.json').read_bytes()),path=path,used_only_for_field_construction=True))
        write(folder/'scene_identity.json',dict(geometry_sha256=geometry_sha,base_t0_sha256=digest(base0.tobytes()),
              base_parameters_unchanged=True,start=list(start),goal=list(goal),added_sources=1,
              total_t0_changed_by_authorized_source=True))
        for method in METHODS:
            flight=execute(occupancy,start,goal,world,method,min(began+600,time.monotonic()+60))
            write(folder/(method+'.raw.json'),flight)
            try:
                flight['verification']=verify_flight(occupancy,start,goal,world,flight)
                assert digest(occupancy.tobytes())==geometry_sha
            except Exception as exc:flight.update(success=False,failure_reason='verification:'+repr(exc))
            write(folder/(method+'.json'),flight)
            keys=['method','success','failure_reason','search_calls','replanning_calls','expanded_nodes','flight_steps',
                  'flight_seconds','distance_m','path_cost','planner_runtime_s','planning_pipeline_s']
            metrics.append(dict(case=case,**{key:flight[key] for key in keys}))
            print(case,method,'searches',flight['search_calls'],'expanded',flight['expanded_nodes'],'steps',flight['flight_steps'],
                  'C',round(flight['path_cost'],4),'success',flight['success'],flush=True)
    with (out/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
    write(out/'numerical_completed.json',dict(groups=6,successes=sum(r['success'] for r in metrics),utc=utc(),wall_s=time.monotonic()-began))
    return out


def render(run_id):
    from .city_comparison_replay import render_case
    out=ROOT/'outputs'/run_id;began=time.monotonic()
    for case in CASES:
        folder=out/case;world=load(folder)
        render_case(folder,world,{m:read(folder/(m+'.json')) for m in METHODS})
    write(out/'render_completed.json',dict(utc=utc(),wall_s=time.monotonic()-began,flight_replays=6))
    return out
