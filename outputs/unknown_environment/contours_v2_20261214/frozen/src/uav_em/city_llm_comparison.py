"""Registered slow-city comparison; externally isolated LLM proposals, CPU only."""
from pathlib import Path
import csv
import json
import math
import shutil
import time
import numpy as np
from .io import ROOT, atomic, digest, read, utc, write
from .voxel_city import AUTHOR_ZIP,author_modules
from .city_search_methods import search, validate_path

CASES = [('development',2026121011,2026121013,2026121117),
         ('validation',2026121211,2026121213,2026121217)]
METHODS = ['author_periodic','author_event','strong_event','weighted_event',
           'eta_event','numeric_portfolio','llm_portfolio']
LABELS = dict(author_periodic='Author A* / periodic 10s',author_event='Author A* / route event',
              strong_event='Strong A* / route event',weighted_event='Weighted A* / snapshot',
              eta_event='Weighted A* / ETA proxy',numeric_portfolio='Numeric waypoint portfolio / ETA',
              llm_portfolio='LLM waypoint portfolio / ETA')
SOURCE_FILES = ['run.py','requirements.txt','src/uav_em/cli.py',
                'docs/city_llm_comparison_trial.md','src/uav_em/voxel_city.py',
                'src/uav_em/city_llm_comparison.py','src/uav_em/city_search_methods.py',
                'src/uav_em/city_risk_dynamics.py','src/uav_em/city_replan_trigger.py',
                'src/uav_em/city_comparison_replay.py','tests/test_city_llm_comparison.py',
                'tests/test_city_search_methods.py','tests/test_city_risk_dynamics.py',
                'tests/test_city_replan_trigger.py']


def fees(risk):
    bins = np.minimum((np.clip(np.asarray(risk,dtype=np.float64),0,1)*5).astype(int),4)
    from .city_replan_trigger import ENTERING_COSTS
    return ENTERING_COSTS[bins]


def field_costs(world, position, step, forecast):
    if forecast:
        coords = world.coordinates
        eta = step+sum(abs(axis-position[i]) for i,axis in enumerate(coords))
        points = np.moveaxis(coords,0,-1)
        risk = world.points(points,eta)
    else:
        risk = world.field(step)
    return risk,fees(risk)


def route_forecast(world,path,step):
    path = np.asarray(path,dtype=int)
    if len(path)<=1:return 0.
    risks = world.points(path[1:],step+np.arange(1,len(path)))
    return float(fees(risks).sum())


def waypoint_packet(occupancy,start,goal,world):
    start,goal = np.asarray(start),np.asarray(goal)
    delta = goal-start
    perpendicular = np.array([-delta[1],delta[0],0.],dtype=float)
    perpendicular /= max(np.linalg.norm(perpendicular),1.)
    free = np.argwhere(~occupancy.astype(bool))
    candidates = []
    seen = set()
    for shift in [-24,-12,0,12,24]:
        for altitude in sorted(set([int(max(start[2],goal[2])),18,23])):
            target = np.rint((start+goal)/2+shift*perpendicular).astype(int)
            target[2] = min(altitude,occupancy.shape[2]-1)
            target = np.clip(target,0,np.asarray(occupancy.shape)-1)
            distances = abs(free-target).sum(axis=1)
            closest = int(np.argmin(distances))
            if distances[closest]>10:continue
            point = free[closest]
            key = tuple(point)
            if key in seen:continue
            seen.add(key)
            segments=[]
            length=0
            for a,b in [(start,point),(point,goal)]:
                count=max(int(abs(a-b).sum()),1)
                samples=np.rint(np.linspace(a,b,count+1)).astype(int)
                segments.append(samples if not length else samples[1:])
                length+=count
            line=np.concatenate(segments)
            means=[float(world.points(line,float(t)).mean()) for t in [0,80,160]]
            occupied=float(occupancy[tuple(line.T)].mean())
            score=float(length*fees(np.mean(means))+20*occupied)
            candidates.append(dict(id=f'W{len(candidates):02d}',voxel=point.tolist(),
                                   offset_voxels=shift,manhattan_steps=length,
                                   line_occupied_fraction=round(occupied,4),
                                   line_mean_risk_t0_80_160=[round(v,4) for v in means],
                                   numeric_proxy_score=round(score,4)))
    heights=occupancy.sum(axis=2)
    coarse=np.array([[int(heights[i:i+8,j:j+8].max())
                      for j in range(0,occupancy.shape[1],8)]
                     for i in range(0,occupancy.shape[0],8)])
    return dict(schema='uav.public_known_city_waypoints.v1',shape=list(occupancy.shape),
                voxel_m=5,step_seconds=1,start=start.tolist(),goal=goal.tolist(),
                known_global_schedule=True,time_s=0,maximum_flight_steps=400,
                action='six-neighbor, no waiting, positive entering cost',
                cost='1+exp(q); risk bins .2/.4/.6/.8; q=-.5,0,.5,1,1.5',
                waypoint_candidates=candidates,building_height_max_8x8=coarse.tolist(),
                coarse_axes='rows x blocks, columns y blocks, height in voxels',
                risk_components=world.components,risk_schedules=world.schedules,
                risk_formula='Gaussian sum, radius/amplitude sinusoidal, fixed initial normalization, clipped [0,1]',
                risk_normalization=world.scale,
                note='Line samples are not valid paths. Numeric scores are crude proxies, not solved route costs. '
                     'Every proposal uses the same full-grid numerical connector. Direct route always retained.')


def actor_prompt(packet):
    return ('You are an isolated scientific UAV waypoint proposal actor. Use ONLY the public JSON below. '
            'Do not use tools, files, other agents, workspace, or any other context. '
            'The global deterministic schedule is public; this is NOT unknown-map sensing. '
            'Choose exactly two alternative waypoint ID sequences, each containing exactly one ID. '
            'Try to reduce actual arrival-time route cost without excessive detour; account for altitude, '
            'buildings and slow changes. Numerical full-grid searches will validate/connect them. '
            'A direct route is always included. Do not output code or invent scores. '
            'Return only JSON {"proposals":[["W.."],["W.."]],"reason":"brief reasoning"}. '
            'Do not assume your choice beats numerical ranking.\nPUBLIC_PACKET\n'+json.dumps(packet,ensure_ascii=False))


def numeric_proposals(packet):
    candidates=sorted(packet['waypoint_candidates'],key=lambda c:(c['numeric_proxy_score'],c['id']))
    return [[candidate['id']] for candidate in candidates[:2]]


def validate_proposals(packet,response):
    if not isinstance(response,dict):raise ValueError('actor JSON must be an object')
    proposals=response.get('proposals')
    ids={item['id'] for item in packet['waypoint_candidates']}
    if not isinstance(proposals,list) or len(proposals)!=2:
        raise ValueError('actor must return exactly two proposals')
    for route in proposals:
        if not isinstance(route,list) or len(route)!=1:
            raise ValueError('proposal must contain exactly one ID')
        if any(not isinstance(key,str) or key not in ids for key in route):
            raise ValueError('unknown waypoint ID')
    if proposals[0]==proposals[1]:raise ValueError('two proposals must differ')
    return proposals


def _freeze(out):
    hashes={}
    for name in SOURCE_FILES:
        file=ROOT/name
        target=out/'frozen_source'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(file,target)
        hashes[name]=digest(file.read_bytes())
    return hashes


def prepare(run_id):
    from .city_risk_dynamics import make_slow_scene
    if not run_id or Path(run_id).name!=run_id:raise ValueError('single directory name required')
    out=ROOT/'outputs'/run_id
    out.mkdir(exist_ok=False)
    registration=dict(schema='uav.slow_city_llm_comparison.v1',utc=utc(),
                      cases=CASES,methods=METHODS,contract='docs/city_llm_comparison_trial.md',
                      frozen_sha256=_freeze(out),cpu_budget_s=2400,per_flight_budget_s=120,
                      llm_calls_registered=2,llm_soft_limit_s=180,gpu=False,training=False)
    write(out/'registration.json',registration)
    for name,city_seed,risk_seed,schedule_seed in CASES:
        folder=out/name
        folder.mkdir()
        began=time.monotonic()
        occupancy,start,goal,world,geometric,metadata=make_slow_scene(city_seed,risk_seed,schedule_seed)
        np.savez_compressed(folder/'scene.npz',occupancy=occupancy,start=start,goal=goal,
                            risk_t0=world.field(0),voxel_m=5.)
        write(folder/'risk_model.json',dict(kind='slow_multimode_v1',shape=world.shape,
              components=world.components,schedules=world.schedules,scale=world.scale,metadata=metadata))
        write(folder/'geometry.json',geometric)
        packet=waypoint_packet(occupancy,start,goal,world)
        write(folder/'public_packet.json',packet)
        write(folder/'numeric_proposals.json',dict(proposals=numeric_proposals(packet)))
        (folder/'actor_prompt.txt').write_text(actor_prompt(packet))
        write(folder/'preparation.json',dict(wall_s=time.monotonic()-began,utc=utc(),
              packet_sha256=digest(packet),prompt_sha256=digest((folder/'actor_prompt.txt').read_bytes())))
    registration['input_sha256']={str(p.relative_to(out)):digest(p.read_bytes())
          for name,*_ in CASES for p in (out/name).iterdir() if p.is_file()}
    registration['author_archive_sha256']=digest(AUTHOR_ZIP.read_bytes())
    atomic(out/'registration.json',registration)
    print(out,flush=True)
    return out


def load_case(folder):
    from .city_risk_dynamics import SlowRisk
    scene=np.load(Path(folder)/'scene.npz')
    model=read(Path(folder)/'risk_model.json')
    world=SlowRisk(tuple(model['shape']),model['components'],model['schedules'],model['scale'])
    return scene['occupancy'],tuple(int(v) for v in scene['start']),tuple(int(v) for v in scene['goal']),world


def _finite(result):
    # The search API uses infinity on failure; evidence JSON forbids NaN/Infinity.
    return {key:None if isinstance(value,float) and not math.isfinite(value) else value
            for key,value in result.items()}


def _plan(occupancy,start,goal,world,step,method,packet,proposals,deadline):
    began=time.monotonic()
    forecast=method in ['eta_event','numeric_portfolio','llm_portfolio']
    build=time.monotonic()
    risk,costs=field_costs(world,start,step,forecast)
    field_wall=time.monotonic()-build
    records=[]
    if method.startswith('author'):
        result=author_modules()['planners.astar_3d'].astar_3d(
            occupancy,risk,start,goal,beta=1.,connectivity=6,heuristic_weight=1.)
        records.append(dict(candidate='direct',**_finite(result)))
    else:
        base_method='astar' if method=='strong_event' else 'weighted_astar'
        result=search(occupancy,costs,start,goal,method=base_method,deadline=min(deadline,time.monotonic()+60))
        records.append(dict(candidate='direct',**_finite(result)))
    eligible=[]
    if result['success']:eligible.append(('direct',result['path']))
    if method in ['numeric_portfolio','llm_portfolio']:
        lookup={item['id']:tuple(item['voxel']) for item in packet['waypoint_candidates']}
        used=set()
        for proposal in proposals:
            points=[lookup[key] for key in proposal
                    if sum(abs(a-b) for a,b in zip(lookup[key],goal))<sum(abs(a-b) for a,b in zip(start,goal))]
            signature=tuple(points)
            if not points or signature in used:continue
            used.add(signature)
            route=[start]
            legs=[]
            valid=True
            for waypoint in points+[goal]:
                leg=search(occupancy,costs,tuple(route[-1]),tuple(waypoint),method='weighted_astar',
                           deadline=min(deadline,time.monotonic()+60))
                legs.append(_finite(leg))
                if not leg['success']:
                    valid=False
                    break
                route.extend(leg['path'][1:])
            name='via:'+','.join(proposal)
            if valid:
                # Execution terminates on the first visit to the goal.
                first_goal=next(i for i,p in enumerate(route) if tuple(p)==tuple(goal))
                route=route[:first_goal+1]
            records.append(dict(candidate=name,success=valid,legs=legs,path=route if valid else None,
                                runtime=sum(l['runtime'] for l in legs),
                                expanded_nodes=sum(l['expanded_nodes'] for l in legs)))
            if valid:eligible.append((name,route))
    for record in records:
        if record.get('success'):
            path=record['path']
            _,snapshot_fee=validate_path(occupancy,costs,path,start,goal)
            record['complete_eta_field_cost']=snapshot_fee
            record['complete_arrival_forecast_cost']=route_forecast(world,path,step)
    if eligible:
        # Portfolio evaluates actual forecast times; single-method route is unchanged.
        chosen,path=min(eligible,key=lambda pair:(route_forecast(world,pair[1],step),len(pair[1]),pair[0]))
        validate_path(occupancy,costs,path,start,goal)
        adopted_risk=world.points(np.asarray(path),float(step)).tolist()
        success=True
        reason=None
    else:
        chosen,path,adopted_risk=None,None,None
        success=False
        reason=records[0].get('failure_reason','no_valid_candidate')
    return dict(step=step,time_s=float(step),success=success,failure_reason=reason,path=path,
                chosen_candidate=chosen,candidates=records,adopted_snapshot_risk=adopted_risk,
                planning_field_sha256=digest(risk.tobytes()),forecast_eta_proxy=forecast,
                field_wall_s=field_wall,wall_s=time.monotonic()-began,
                runtime=sum(r['runtime'] for r in records),
                expanded_nodes=sum(r['expanded_nodes'] for r in records))


def execute(occupancy,start,goal,world,method,packet,proposals,deadline):
    from .city_replan_trigger import evaluate_route_change
    began=time.monotonic()
    position=tuple(int(v) for v in start)
    goal=tuple(int(v) for v in goal)
    step=0
    total=0.
    plans=[]
    events=[]
    risk0=float(world.points(np.array([position]),0)[0])
    trajectory=[dict(step=0,time_s=0.,voxel=list(position),risk=risk0,transition_cost=0.,cumulative_cost=0.)]
    active=None
    failure=None
    replan=True
    check_wall=0.
    infrastructure_failure=False
    try:
        while position!=goal and step<400:
            if time.monotonic()>deadline:
                failure='flight_wall_budget'
                break
            if replan:
                active=_plan(occupancy,position,goal,world,step,method,packet,proposals,deadline)
                active['committed_prefix']=[list(position)]
                plans.append(active)
                if time.monotonic()>deadline:
                    failure='flight_wall_budget_after_planning'
                    break
                if not active['success']:
                    failure=active['failure_reason']
                    break
                replan=False
            elapsed=step-active['step']
            if elapsed+1>=len(active['path']):
                failure='adopted_route_exhausted'
                break
            next_position=tuple(active['path'][elapsed+1])
            if occupancy[next_position] or sum(abs(a-b) for a,b in zip(position,next_position))!=1:
                failure='invalid_executed_action'
                break
            position=next_position
            step+=1
            risk=float(world.points(np.array([position]),step)[0])
            fee=float(fees(risk))
            total+=fee
            trajectory.append(dict(step=step,time_s=float(step),voxel=list(position),risk=risk,
                                   transition_cost=fee,cumulative_cost=total))
            active['committed_prefix'].append(list(position))
            if position==goal:break
            if method=='author_periodic':
                replan=(step-active['step'])>=10
            elif step%5==0:
                check_start=time.monotonic()
                elapsed=step-active['step']
                suffix=np.array(active['path'][elapsed+1:],dtype=int).reshape(-1,3)
                now=world.points(suffix,step)
                original=np.asarray(active['adopted_snapshot_risk'][elapsed+1:])
                event=evaluate_route_change(now,original,elapsed,exhausted=len(suffix)==0)
                event.update(step=step,time_s=float(step),plan_step=active['step'])
                events.append(event)
                replan=event['should_replan']
                check_wall+=time.monotonic()-check_start
    except Exception as exc:
        failure='execution_exception:'+repr(exc)
        infrastructure_failure=True
    success=position==goal
    return dict(method=method,label=LABELS[method],planner=LABELS[method],
                trigger_policy='periodic 10s' if method=='author_periodic' else 'route event: check 5s / cooldown 15s',
                success=success,failure_reason=None if success else (failure or 'maximum_400_steps'),
                trajectory=trajectory,plans=plans,check_events=events,steps=step,
                distance_m=step*5.,flight_seconds=float(step),path_cost=total,electromagnetic_cost=total-step,
                planning_calls=len(plans),expanded_nodes=sum(p['expanded_nodes'] for p in plans),
                planner_runtime_s=sum(p['runtime'] for p in plans),
                planning_pipeline_s=(time.monotonic()-began if infrastructure_failure else sum(p['wall_s'] for p in plans)+check_wall),
                field_build_s=sum(p['field_wall_s'] for p in plans),trigger_check_s=check_wall,
                execution_pipeline_wall_s=time.monotonic()-began)


def verify_flight(occupancy,start,goal,world,flight):
    path=np.asarray([row['voxel'] for row in flight['trajectory']])
    assert np.array_equal(path[0],start)
    assert not occupancy[tuple(path.T)].any()
    assert np.all(abs(np.diff(path,axis=0)).sum(axis=1)==1)
    if flight['success']:assert np.array_equal(path[-1],goal)
    risks=world.points(path,np.arange(len(path)))
    recorded=np.array([r['risk'] for r in flight['trajectory']])
    assert np.allclose(risks,recorded,atol=1e-7)
    assert math.isclose(float(fees(risks[1:]).sum()),flight['path_cost'],rel_tol=1e-10)
    for plan in flight['plans']:
        if not plan['success']:continue
        rebuilt,_=field_costs(world,tuple(plan['path'][0]),plan['step'],plan['forecast_eta_proxy'])
        assert digest(rebuilt.tobytes())==plan['planning_field_sha256']
        prefix=plan['committed_prefix']
        assert np.array_equal(path[plan['step']:plan['step']+len(prefix)],prefix)
        freeze=world.points(np.array(plan['path']),plan['step'])
        assert np.allclose(freeze,plan['adopted_snapshot_risk'],atol=1e-7)
        costs=fees(freeze)
        # Independent legality check, entering fees are irrelevant here.
        validate_path(occupancy,np.ones(occupancy.shape),plan['path'],plan['path'][0],goal)
    return dict(collision_free=True,six_neighbor=True,actual_arrival_risk_recomputed=True,
                adopted_snapshot_verified=True,executed_prefixes_verified=True,steps=len(path)-1)


def run_registered(run_id):
    out=ROOT/'outputs'/run_id
    registration=read(out/'registration.json')
    if digest(AUTHOR_ZIP.read_bytes())!=registration['author_archive_sha256']:
        raise ValueError('author archive changed')
    for name,sha in registration['frozen_sha256'].items():
        if digest((ROOT/name).read_bytes())!=sha:raise ValueError('source changed since prepare: '+name)
    for name,sha in registration.get('input_sha256',{}).items():
        if digest((out/name).read_bytes())!=sha:raise ValueError('registered input changed: '+name)
    began=time.monotonic()
    metrics=[]
    for index,(name,*_) in enumerate(CASES):
        folder=out/name
        occupancy,start,goal,world=load_case(folder)
        packet=read(folder/'public_packet.json')
        actor_error=None
        actor_meta={}
        try:
            actor_meta=read(folder/'actor_provenance.json')
            response=read(folder/'actor_response.json')
            llm_proposals=validate_proposals(packet,response)
            if actor_meta['prompt_sha256']!=digest((folder/'actor_prompt.txt').read_bytes()):
                raise ValueError('actor prompt SHA mismatch')
            if actor_meta['response_sha256']!=digest((folder/'actor_response.txt').read_bytes()):
                raise ValueError('actor response SHA mismatch')
            if actor_meta.get('response_wall_s') is None:
                raise ValueError('actor timing unavailable')
            if actor_meta['response_wall_s']>180:
                raise ValueError('actor call exceeded registered soft wall limit')
            if not actor_meta.get('fork_turns_none') or not actor_meta.get('tools_used')==False:
                raise ValueError('actor isolation provenance incomplete')
        except (ValueError,FileNotFoundError,KeyError,TypeError) as exc:
            actor_error=repr(exc)
            llm_proposals=[]
        order=METHODS[index:]+METHODS[:index]
        for method in order:
            if (folder/(method+'.json')).exists():
                flight=read(folder/(method+'.json'))
            else:
                flight=None
                method_began=time.monotonic()
                try:
                    if method=='llm_portfolio' and actor_error:raise ValueError(actor_error)
                    proposals=llm_proposals if method=='llm_portfolio' else numeric_proposals(packet)
                    flight=execute(occupancy,start,goal,world,method,packet,proposals,
                                   min(began+2400,time.monotonic()+120))
                    write(folder/(method+'.raw.json'),flight)
                    flight['verification']=verify_flight(occupancy,start,goal,world,flight)
                except Exception as exc:
                    # Infrastructure/invalid actor failure is explicit, never substituted.
                    if flight is not None:
                        flight.update(success=False,failure_reason='verification_exception:'+repr(exc))
                    else:flight=dict(method=method,label=LABELS[method],success=False,failure_reason=repr(exc),
                                trajectory=[dict(step=0,time_s=0.,voxel=list(start),risk=float(world.points(np.array([start]),0)[0]),
                                                 transition_cost=0.,cumulative_cost=0.)],
                                plans=[],steps=0,distance_m=0,flight_seconds=0,path_cost=0,
                                electromagnetic_cost=0,planning_calls=0,expanded_nodes=0,
                                planner_runtime_s=0,planning_pipeline_s=0,field_build_s=0,trigger_check_s=0,
                                execution_pipeline_wall_s=time.monotonic()-method_began)
                flight['llm_wall_s']=actor_meta.get('response_wall_s') if method=='llm_portfolio' else 0.
                flight['total_planning_with_llm_s']=(None if flight['llm_wall_s'] is None else flight['planning_pipeline_s']+flight['llm_wall_s'])
                flight['shared_preparation_s']=read(folder/'preparation.json')['wall_s']
                flight['standalone_total_planning_s']=(None if flight['total_planning_with_llm_s'] is None
                      else flight['total_planning_with_llm_s']+flight['shared_preparation_s'])
                write(folder/(method+'.json'),flight)
            print(f"{name}/{method}: success={flight['success']} C={flight['path_cost']:.3f} "
                  f"calls={flight['planning_calls']} search={flight['planner_runtime_s']:.3f}s "
                  f"pipeline+LLM={flight['total_planning_with_llm_s']}s",flush=True)
            keys=['method','success','failure_reason','steps','distance_m','flight_seconds','path_cost',
                  'electromagnetic_cost','planning_calls','expanded_nodes','planner_runtime_s','planning_pipeline_s',
                  'field_build_s','trigger_check_s','llm_wall_s','total_planning_with_llm_s',
                  'shared_preparation_s','standalone_total_planning_s']
            metrics.append(dict(case=name,**{key:flight[key] for key in keys}))
    with (out/'metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    atomic(out/'numerical_completed.json',dict(utc=utc(),wall_s=time.monotonic()-began,groups=len(metrics),
                                             successes=sum(r['success'] for r in metrics)))
    return out


def render(run_id):
    from .city_comparison_replay import render_case
    out=ROOT/'outputs'/run_id
    for name,*_ in CASES:
        folder=out/name
        _,_,_,world=load_case(folder)
        flights={method:read(folder/(method+'.json')) for method in METHODS}
        render_case(folder,world,flights,render_all=True)
    return out
