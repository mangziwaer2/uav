"""Keep saved city geometry; refine only registered dynamics and replay views."""
from pathlib import Path
import csv
import shutil
import time
import numpy as np
from .io import ROOT,read,write,atomic,digest,utc
from .voxel_city import AUTHOR_ZIP,author_modules
from .city_paper_dynamics import PaperDynamicRisk
from .city_visible_dynamics import VisibleDynamicRisk,visible_schedules
from .city_paper_run import execute
from .city_llm_comparison import verify_flight

SOURCE_RUN='paper_city_llm_astar_v1_20261210'
CASES=['development','validation']
METHODS=['author_periodic','author_event','strong_event']
LABELS={'author_periodic':'Dynamic snapshot A* / periodic 10s',
        'author_event':'Dynamic snapshot A* / route event',
        'strong_event':'Dynamic A* / stronger lower bound / route event'}
FILES=['run.py','requirements.txt','src/uav_em/cli.py','AGENTS.md',
       'docs/city_environment_contract.md','docs/city_visual_refinement_trial.md',
       'src/uav_em/city_visual_refinement.py','src/uav_em/city_visible_dynamics.py',
       'src/uav_em/city_paper_dynamics.py','src/uav_em/city_risk_dynamics.py',
       'src/uav_em/voxel_city.py','src/uav_em/city_paper_run.py','src/uav_em/city_llm_astar.py',
       'src/uav_em/city_llm_comparison.py','src/uav_em/city_search_methods.py',
       'src/uav_em/city_replan_trigger.py','src/uav_em/city_comparison_replay.py',
       'src/uav_em/dynamic_city_replay.py','tests/test_city_visible_dynamics.py',
       'tests/test_city_replay_static_geometry.py']


def _world(model,new):
    cls=VisibleDynamicRisk if new else PaperDynamicRisk
    schedule=visible_schedules(model['schedules']) if new else model['schedules']
    return cls(model['shape'],model['components'],schedule,model['scale'])


def _freeze(out):
    hashes={}
    for name in FILES:
        source=ROOT/name;target=out/'frozen_source'/name
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        hashes[name]=digest(source.read_bytes())
    return hashes


def run(run_id):
    if not run_id or Path(run_id).name!=run_id:raise ValueError('single directory name required')
    out=ROOT/'outputs'/run_id;out.mkdir(exist_ok=False)
    source=ROOT/'outputs'/SOURCE_RUN
    registration=dict(schema='uav.fixed_city_visible_dynamics.v1',utc=utc(),source_run=SOURCE_RUN,
                      contract='docs/city_visual_refinement_trial.md',cases=CASES,methods=METHODS,
                      primary_metrics=['flight_seconds','path_cost'],secondary_metrics=['planner_runtime_s','planning_calls'],
                      profile='bounded_visible_v2',cpu_budget_s=600,per_flight_budget_s=120,
                      render_budget_s=600,actor_calls=0,training=False,gpu=False,
                      frozen_sha256=_freeze(out),author_archive_sha256=digest(AUTHOR_ZIP.read_bytes()))
    registration['source_inputs']={str((source/case/name).relative_to(ROOT)):digest((source/case/name).read_bytes())
                                  for case in CASES for name in ['scene.npz','risk_model.json']}
    write(out/'registration.json',registration)
    began=time.monotonic();metrics=[]
    for case in CASES:
        folder=out/case;folder.mkdir()
        original=source/case;model=read(original/'risk_model.json')
        shutil.copyfile(original/'scene.npz',folder/'scene.npz')
        shutil.copyfile(original/'risk_model.json',folder/'original_risk_model.json')
        with np.load(folder/'scene.npz') as scene:
            occupancy=scene['occupancy'];start=tuple(int(v) for v in scene['start']);goal=tuple(int(v) for v in scene['goal'])
            risk0=scene['risk_t0']
        occupancy.flags.writeable=False
        geometry_sha=digest(occupancy.tobytes())
        old=_world(model,False);world=_world(model,True)
        assert world.components==model['components']
        assert np.array_equal(world.field(0),old.field(0))
        assert np.array_equal(world.field(0),risk0)
        seed=model['metadata']['risk_seed']
        ref=author_modules()['data.interference_generator'].generate_interference_field(
            occupancy.shape,np.random.default_rng(seed),start=start,goal=goal,scenario='dense',split='test')
        discrepancy=float(abs(ref-world.field(0)).max());assert discrepancy<=1e-6
        write(folder/'risk_model.json',dict(kind='bounded_visible_v2',shape=world.shape,components=world.components,
              schedules=world.schedules,scale=world.scale,metadata=dict(profile='bounded_visible_v2',radius_multiplier=1.,
              t0_author_max_error=discrepancy,initial_scene_bytes_unchanged=True,geometry_sha256=geometry_sha,
              changes='existing center/amplitude/radius schedules only',dynamics=world.dynamics_metadata())))
        write(folder/'scene_identity.json',dict(source_scene_sha256=digest((original/'scene.npz').read_bytes()),
              delivered_scene_sha256=digest((folder/'scene.npz').read_bytes()),occupancy_sha256=geometry_sha,
              initial_field_exact_same_as_saved=True,t0_author_max_error=discrepancy,
              occupancy_writeable=False,start=list(start),goal=list(goal)))
        for method in METHODS:
            flight=execute(occupancy,start,goal,world,method,[],min(began+600,time.monotonic()+120))
            flight['label']=LABELS[method];flight['planner']=LABELS[method]
            flight['method_source']='classical search evaluated on the same dynamic world; no published static results reused'
            flight['llm_wall_s']=0.
            flight['total_planning_s']=flight['planning_pipeline_s']
            flight['simulation_paused_while_planning']=True
            write(folder/(method+'.raw.json'),flight)
            try:
                flight['verification']=verify_flight(occupancy,start,goal,world,flight)
                assert digest(occupancy.tobytes())==geometry_sha
            except Exception as exc:flight.update(success=False,failure_reason='verification:'+repr(exc))
            write(folder/(method+'.json'),flight)
            row=dict(case=case,method=method,label=LABELS[method],success=flight['success'],failure_reason=flight['failure_reason'],
                     flight_seconds=flight['flight_seconds'],path_cost=flight['path_cost'],distance_m=flight['distance_m'],
                     planning_calls=flight['planning_calls'],expanded_nodes=flight['expanded_nodes'],
                     planner_runtime_s=flight['planner_runtime_s'],planning_pipeline_s=flight['planning_pipeline_s'])
            metrics.append(row)
            print(case,method,'T',row['flight_seconds'],'C',row['path_cost'],'arrived',row['success'],flush=True)
        assert digest(occupancy.tobytes())==geometry_sha
    with (out/'metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
    write(out/'numerical_completed.json',dict(utc=utc(),groups=6,successes=sum(row['success'] for row in metrics),wall_s=time.monotonic()-began))
    return out


def render(run_id):
    from .city_comparison_replay import render_case
    out=ROOT/'outputs'/run_id;began=time.monotonic()
    for case in CASES:
        folder=out/case;model=read(folder/'risk_model.json')
        world=VisibleDynamicRisk(model['shape'],model['components'],model['schedules'],model['scale'])
        render_case(folder,world,{m:read(folder/(m+'.json')) for m in METHODS})
    # Render previous adopted flight with its original v1 field; no trajectory is rerun.
    previous=out/'previous_flight_replay_fix';previous.mkdir(exist_ok=False)
    source=ROOT/'outputs'/SOURCE_RUN/'validation'
    shutil.copyfile(source/'scene.npz',previous/'scene.npz')
    shutil.copyfile(source/'llm_guided.json',previous/'llm_guided.json')
    shutil.copyfile(source/'risk_model.json',previous/'risk_model.json')
    model=read(previous/'risk_model.json');world=_world(model,False)
    render_case(previous,world,{'llm_guided':read(previous/'llm_guided.json')})
    write(previous/'provenance.json',dict(kind='saved_flight_rerender_only',source=str(source.relative_to(ROOT)),
          old_flight_sha256=digest((source/'llm_guided.json').read_bytes()),
          copied_flight_sha256=digest((previous/'llm_guided.json').read_bytes()),
          risk_profile='original v1, not new dynamics',new_planning_or_actor_calls=0))
    write(out/'render_completed.json',dict(utc=utc(),wall_s=time.monotonic()-began,flight_replays=7))
    return out
