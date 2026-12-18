"""Restore exact author initial fields, add bounded dynamics, apply LLM-A* priority."""
from pathlib import Path
import csv
import json
import math
import shutil
import time
import numpy as np
from .io import ROOT,write,read,atomic,digest,utc
from .voxel_city import AUTHOR_ZIP,author_modules
from .city_search_methods import search as strong_search,validate_path
from .city_llm_comparison import fees,waypoint_packet,verify_flight
from .city_replan_trigger import evaluate_route_change

CASES=[('development',2026121011,2026121013,2026121117),
       ('validation',2026121211,2026121213,2026121217)]
METHODS=['author_periodic','author_event','strong_event','matched_astar',
         'goal_guided','numeric_guided','llm_guided']
LABELS=dict(author_periodic='Author A* / periodic 10s',author_event='Author A* / route event',
            strong_event='Strong A* / route event',matched_astar='Matched A* / Euclidean',
            goal_guided='Paper priority / goal-only control',numeric_guided='Paper priority / numeric targets',
            llm_guided='LLM-A* priority / LLM targets')
FILES=['run.py','requirements.txt','src/uav_em/cli.py','docs/city_paper_restoration_trial.md',
       'docs/llm_astar_direct_adaptation.md','src/uav_em/city_paper_run.py',
       'src/uav_em/city_paper_dynamics.py','src/uav_em/city_llm_astar.py',
       'src/uav_em/city_llm_comparison.py','src/uav_em/city_risk_dynamics.py',
       'src/uav_em/voxel_city.py','src/uav_em/city_search_methods.py',
       'src/uav_em/city_replan_trigger.py','src/uav_em/city_comparison_replay.py',
       'tests/test_city_paper_dynamics.py','tests/test_city_llm_astar.py','tests/test_city_paper_run.py']


def load(folder):
    from .city_paper_dynamics import PaperDynamicRisk
    model=read(Path(folder)/'risk_model.json')
    with np.load(Path(folder)/'scene.npz') as data:
        occupancy=data['occupancy'];start=tuple(int(v) for v in data['start']);goal=tuple(int(v) for v in data['goal'])
    return occupancy,start,goal,PaperDynamicRisk(model['shape'],model['components'],model['schedules'],model['scale'])


def prompt(packet):
    return ('You are an isolated scientific actor implementing the target-proposal stage of Meng et al. '
            'LLM-A* (EMNLP Findings 2024 Algorithm 1). Use ONLY the public JSON below. '
            'Do not use tools, files, other agents, or other context. '
            'Return one ordered list of 1 to 3 distinct waypoint IDs. They guide the OPEN priority '
            'f=g+Euclidean_to_goal+Euclidean_to_current_target in ONE full-grid search; '
            'the current target advances when generated as a neighbor, reprioritizing OPEN. '
            'The route need not visit every target. Goal is appended automatically. '
            'Choose targets to help find a short, low-risk, collision-free route with fewer expansions. '
            'No separate route search or scoring has been performed for these points. '
            'Every actual edge is checked and charged numerically. '
            'This is the author original localized field with only bounded slow dynamics. '
            'Output only JSON {"waypoint_ids":["W.."],"reason":"brief justification"}.\nPUBLIC_PACKET\n'
            +json.dumps(packet,ensure_ascii=False))


def proposals(packet,response):
    if not isinstance(response,dict):raise ValueError('actor JSON must be object')
    ids=response.get('waypoint_ids')
    known={c['id']:tuple(c['voxel']) for c in packet['waypoint_candidates']}
    if not isinstance(ids,list) or not 1<=len(ids)<=3 or any(not isinstance(v,str) or v not in known for v in ids):
        raise ValueError('actor must supply 1-3 known waypoint IDs')
    if len(set(ids))!=len(ids):raise ValueError('duplicate waypoint IDs')
    return [known[v] for v in ids]


def numeric_targets(packet):
    items=sorted(packet['waypoint_candidates'],key=lambda c:(c['line_occupied_fraction'],c['manhattan_steps'],
                 sum(c['line_mean_risk_t0_80_160']),c['id']))
    return [tuple(items[0]['voxel'])] if items else []


def prepare(run_id):
    from .city_paper_dynamics import make_paper_scene
    if not run_id or Path(run_id).name!=run_id:raise ValueError('single directory required')
    out=ROOT/'outputs'/run_id;out.mkdir(exist_ok=False)
    hashes={}
    for name in FILES:
        source=ROOT/name;target=out/'frozen_source'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target);hashes[name]=digest(source.read_bytes())
    registration=dict(schema='uav.paper_restored_llm_astar.v1',utc=utc(),cases=CASES,methods=METHODS,
                      contract='docs/city_paper_restoration_trial.md',frozen_sha256=hashes,
                      author_archive_sha256=digest(AUTHOR_ZIP.read_bytes()),llm_calls_registered=2,
                      numerical_budget_s=1200,render_budget_s=1200,gpu=False,training=False)
    write(out/'registration.json',registration)
    for name,cseed,rseed,dseed in CASES:
        began=time.monotonic();folder=out/name;folder.mkdir()
        occupancy,start,goal,world,geometry,meta=make_paper_scene(cseed,rseed,dseed)
        np.savez_compressed(folder/'scene.npz',occupancy=occupancy,start=start,goal=goal,
                            risk_t0=world.field(0),voxel_m=5.)
        write(folder/'risk_model.json',dict(kind='paper_bounded_dynamics_v1',shape=world.shape,
              components=world.components,schedules=world.schedules,scale=world.scale,metadata=meta))
        write(folder/'geometry.json',geometry)
        packet=waypoint_packet(occupancy,start,goal,world)
        packet['scope']='Exact author t0 field; bounded dynamics only. No radius amplification.'
        packet['note']='Line samples are descriptors, not valid routes. No solved candidate scores. Ordered targets affect priority within ONE full-grid search; no separate connector portfolio or retained direct-route candidate.'
        packet['risk_formula']='Gaussian sum; amplitude and radius vary with signed .2/.1 sin, fixed t0 scale; public directions in schedules'
        for candidate in packet['waypoint_candidates']:candidate.pop('numeric_proxy_score',None)
        write(folder/'public_packet.json',packet)
        (folder/'actor_prompt.txt').write_text(prompt(packet))
        write(folder/'preparation.json',dict(wall_s=time.monotonic()-began,utc=utc()))
    registration['input_sha256']={str(p.relative_to(out)):digest(p.read_bytes()) for name,*_ in CASES for p in (out/name).iterdir() if p.is_file()}
    atomic(out/'registration.json',registration)
    print(out,flush=True);return out


def _finite(result):
    return {k:None if isinstance(v,float) and not math.isfinite(v) else v for k,v in result.items()}


def plan(occupancy,start,goal,world,step,method,targets,deadline):
    from .city_llm_astar import search as paper_search
    began=time.monotonic();field_start=began
    field=world.field(step);costs=fees(field);field_wall=time.monotonic()-field_start
    if method.startswith('author'):
        result=author_modules()['planners.astar_3d'].astar_3d(occupancy,field,start,goal,beta=1.,connectivity=6,heuristic_weight=1.)
    elif method=='strong_event':
        result=strong_search(occupancy,costs,start,goal,deadline=min(deadline,time.monotonic()+60))
    else:
        remaining=[p for p in targets if sum(abs(a-b) for a,b in zip(p,goal))<sum(abs(a-b) for a,b in zip(start,goal))]
        if method=='goal_guided':remaining=[]
        result=paper_search(occupancy,costs,start,goal,remaining,
                            mode='astar' if method=='matched_astar' else 'llm_astar',
                            deadline=min(deadline,time.monotonic()+60),base_heuristic='euclidean')
    result=_finite(result)
    path=result.get('path')
    if result['success']:
        validate_path(occupancy,costs,path,start,goal)
        frozen=world.points(np.asarray(path),step).tolist()
    else:frozen=None
    return dict(**result,step=step,time_s=float(step),planning_field_sha256=digest(field.tobytes()),
                forecast_eta_proxy=False,adopted_snapshot_risk=frozen,field_wall_s=field_wall,
                wall_s=time.monotonic()-began,committed_prefix=[list(start)])


def execute(occupancy,start,goal,world,method,targets,deadline):
    began=time.monotonic();step=0;position=start;total=0.;plans=[];events=[];active=None;replan=True
    checks_wall=0.;failure=None
    trajectory=[dict(step=0,time_s=0.,voxel=list(position),risk=float(world.points(np.array([position]),0)[0]),transition_cost=0.,cumulative_cost=0.)]
    try:
        while position!=goal and step<400:
            if time.monotonic()>deadline:failure='flight_wall_budget';break
            if replan:
                active=plan(occupancy,position,goal,world,step,method,targets,deadline);plans.append(active)
                if time.monotonic()>deadline:failure='flight_wall_budget_after_plan';break
                if not active['success']:failure=active['failure_reason'];break
                replan=False
            elapsed=step-active['step']
            if elapsed+1>=len(active['path']):failure='exhausted_route';break
            nxt=tuple(active['path'][elapsed+1])
            if occupancy[nxt] or sum(abs(a-b) for a,b in zip(position,nxt))!=1:failure='invalid_action';break
            position=nxt;step+=1
            risk=float(world.points(np.array([position]),step)[0]);fee=float(fees(risk));total+=fee
            trajectory.append(dict(step=step,time_s=float(step),voxel=list(position),risk=risk,
                                   transition_cost=fee,cumulative_cost=total))
            active['committed_prefix'].append(list(position))
            if position==goal:break
            if method=='author_periodic':replan=step-active['step']>=10
            elif step%5==0:
                check=time.monotonic();elapsed=step-active['step']
                suffix=np.array(active['path'][elapsed+1:],dtype=int).reshape(-1,3)
                event=evaluate_route_change(world.points(suffix,step),active['adopted_snapshot_risk'][elapsed+1:],elapsed)
                event.update(step=step,time_s=float(step),plan_step=active['step']);events.append(event)
                replan=event['should_replan'];checks_wall+=time.monotonic()-check
    except Exception as exc:failure='execution_exception:'+repr(exc)
    return dict(method=method,label=LABELS[method],planner=LABELS[method],success=position==goal,
                failure_reason=None if position==goal else failure or 'maximum_400_steps',
                trajectory=trajectory,plans=plans,check_events=events,steps=step,distance_m=step*5.,
                flight_seconds=float(step),path_cost=total,electromagnetic_cost=total-step,
                trigger_policy='periodic 10s' if method=='author_periodic' else 'route event: check5s / cooldown15s',
                planning_calls=len(plans),expanded_nodes=sum(p['expanded_nodes'] for p in plans),
                planner_runtime_s=sum(p['runtime'] for p in plans),
                planning_pipeline_s=sum(p['wall_s'] for p in plans)+checks_wall,
                execution_wall_s=time.monotonic()-began,trigger_check_s=checks_wall)


def run(run_id):
    out=ROOT/'outputs'/run_id;registration=read(out/'registration.json')
    for base,key in [(ROOT,'frozen_sha256'),(out,'input_sha256')]:
        for name,sha in registration[key].items():
            if digest((base/name).read_bytes())!=sha:raise ValueError('registered bytes changed: '+name)
    if digest(AUTHOR_ZIP.read_bytes())!=registration['author_archive_sha256']:raise ValueError('author ZIP changed')
    began=time.monotonic();metrics=[]
    for index,(case,*_) in enumerate(CASES):
        folder=out/case;occupancy,start,goal,world=load(folder);packet=read(folder/'public_packet.json')
        actor_error=None;llm_targets=[];meta={}
        try:
            meta=read(folder/'actor_provenance.json');response=read(folder/'actor_response.json')
            if not meta.get('fork_turns_none') or meta.get('tools_used')!=False:raise ValueError('isolation incomplete')
            if meta['response_wall_s']>180:raise ValueError('LLM soft wall budget exceeded')
            if meta['prompt_sha256']!=digest((folder/'actor_prompt.txt').read_bytes()):raise ValueError('prompt SHA')
            if meta['response_sha256']!=digest((folder/'actor_response.txt').read_bytes()):raise ValueError('response SHA')
            llm_targets=proposals(packet,response)
        except Exception as exc:actor_error=repr(exc)
        for method in METHODS[index:]+METHODS[:index]:
            if (folder/(method+'.json')).exists():flight=read(folder/(method+'.json'))
            else:
                if method=='llm_guided' and actor_error:
                    flight=execute(occupancy,start,goal,world,method,[],time.monotonic()-1)
                    flight.update(success=False,failure_reason='actor_invalid:'+actor_error)
                else:
                    targets=llm_targets if method=='llm_guided' else numeric_targets(packet)
                    flight=execute(occupancy,start,goal,world,method,targets,min(began+1200,time.monotonic()+120))
                write(folder/(method+'.raw.json'),flight)
                try:flight['verification']=verify_flight(occupancy,start,goal,world,flight)
                except Exception as exc:flight.update(success=False,failure_reason='verification_failed:'+repr(exc))
                flight['llm_wall_s']=meta.get('response_wall_s') if method=='llm_guided' else 0.
                flight['total_planning_s']=None if flight['llm_wall_s'] is None else flight['planning_pipeline_s']+flight['llm_wall_s']
                flight['shared_preparation_s']=read(folder/'preparation.json')['wall_s']
                write(folder/(method+'.json'),flight)
            print(case,method,'success',flight['success'],'C',round(flight['path_cost'],4),
                  'plans',flight['planning_calls'],'search',round(flight['planner_runtime_s'],4),flush=True)
            keys=['method','success','failure_reason','distance_m','steps','path_cost','planning_calls','expanded_nodes',
                  'planner_runtime_s','planning_pipeline_s','llm_wall_s','total_planning_s','shared_preparation_s']
            metrics.append(dict(case=case,**{key:flight[key] for key in keys}))
    with (out/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
    write(out/'numerical_completed.json',dict(groups=len(metrics),successes=sum(r['success'] for r in metrics),wall_s=time.monotonic()-began,utc=utc()))
    return out


def render(run_id):
    from .city_comparison_replay import render_case
    out=ROOT/'outputs'/run_id
    for case,*_ in CASES:
        folder=out/case;_,_,_,world=load(folder)
        render_case(folder,world,{m:read(folder/(m+'.json')) for m in METHODS},render_all=True)
    return out
