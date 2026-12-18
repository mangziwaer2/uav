"""Traditional author A* on a known, changing global urban risk map."""
from pathlib import Path
from zipfile import ZipFile
import shutil
import time
import numpy as np
from .io import ROOT,atomic,digest,utc,write
from .voxel_city import AUTHOR_FILES,AUTHOR_ZIP,author_modules,make_scene

VOXEL_M = 5.
STEP_SECONDS = 1.
REPLAN_STEPS = 10
MAX_STEPS = 400


def execute(occupancy,start,goal,world,deadline):
    modules = author_modules()
    astar = modules['planners.astar_3d'].astar_3d
    utilities = modules['planners.utils']
    position = tuple(start)
    initial_risk = float(world.field(0.)[position])
    trajectory = [dict(step=0,time_s=0.,voxel=list(position),risk=initial_risk,
                       transition_cost=0.,cumulative_cost=0.)]
    plans = []
    steps = 0
    cost = 0.
    failed = None
    while position!=tuple(goal) and steps<MAX_STEPS:
        if time.monotonic()>deadline:raise TimeoutError('registered numerical wall-clock limit reached')
        snapshot = world.field(steps*STEP_SECONDS)
        result = astar(occupancy,snapshot,position,tuple(goal),beta=1.,connectivity=6,heuristic_weight=1.)
        plan = dict(step=steps,time_s=steps*STEP_SECONDS,snapshot_sha256=digest(snapshot.tobytes()),
                    source='author traditional A*, current global snapshot',**result)
        plans.append(plan)
        if not result['success']:
            failed = result['failure_reason']
            break
        path = result['path']
        count = min(REPLAN_STEPS,len(path)-1,MAX_STEPS-steps)
        plan['committed_prefix'] = [list(point) for point in path[:count+1]]
        for next_position in path[1:count+1]:
            next_position = tuple(next_position)
            if occupancy[next_position] or sum(abs(a-b) for a,b in zip(position,next_position))!=1:
                raise AssertionError('executed step failed occupancy or six-neighbor check')
            steps += 1
            position = next_position
            risk = float(world.field(steps*STEP_SECONDS)[position])
            fee = 1.+utilities.interference_penalty(risk)
            cost += fee
            trajectory.append(dict(step=steps,time_s=steps*STEP_SECONDS,voxel=list(position),risk=risk,
                                   transition_cost=fee,cumulative_cost=cost))
        print(f'A*: t={steps:.0f}s, voxel={position}, planned {len(path)-1} moves, executed {count}, risk={risk:.3f}',flush=True)
    success = position==tuple(goal)
    return dict(success=success,failure_reason=None if success else (failed or 'maximum_400_steps'),
                trajectory=trajectory,plans=plans,steps=steps,flight_seconds=steps*STEP_SECONDS,
                distance_m=steps*VOXEL_M,path_cost=cost,electromagnetic_cost=cost-steps,
                planning_calls=len(plans),expanded_nodes=sum(p['expanded_nodes'] for p in plans),
                planner_runtime_s=sum(p['runtime'] for p in plans),beta=1.,
                planner='author traditional A* with Manhattan heuristic, replanned every 10 moves')


def run(run_id):
    if not run_id or Path(run_id).name!=run_id:raise ValueError('single directory name required')
    out = ROOT/'outputs'/run_id
    out.mkdir(exist_ok=False)
    began = time.monotonic()
    files = [ROOT/'run.py',ROOT/'requirements.txt',ROOT/'docs/dynamic_city_astar_trial.md',
             ROOT/'src/uav_em/voxel_city.py',ROOT/'src/uav_em/dynamic_city_astar.py',
             ROOT/'src/uav_em/dynamic_city_replay.py',ROOT/'src/uav_em/cli.py',
             ROOT/'tests/test_dynamic_city_astar.py']
    frozen = out/'frozen_source'
    hashes = {}
    for file in files:
        target = frozen/file.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(file,target)
        hashes[str(file.relative_to(ROOT))] = digest(file.read_bytes())
    with ZipFile(AUTHOR_ZIP) as archive:
        for member in AUTHOR_FILES:
            target = out/'author_source'/member
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(archive.read(member))
    write(out/'registration.json',dict(schema='uav.dynamic_city_astar.demo.v1',utc=utc(),
          source_archive=str(AUTHOR_ZIP.relative_to(ROOT)),source_archive_sha256=digest(AUTHOR_ZIP.read_bytes()),
          shape=[96,96,24],city_seed=2026121011,risk_seed=2026121013,schedule_seed=2026121017,
          scenario='dense',density=2.,voxel_m=VOXEL_M,step_seconds=STEP_SECONDS,
          replan_steps=REPLAN_STEPS,max_steps=MAX_STEPS,cpu_wall_limit_s=1800,render_limit_s=600,
          llm_calls=0,gpu=False,training=False,frozen_sha256=hashes))
    try:
        occupancy,start,goal,world,geometric,discrepancy = make_scene()
        np.savez_compressed(out/'scene.npz',occupancy=occupancy,start=start,goal=goal,
                            risk_t0=world.field(0.),voxel_m=VOXEL_M)
        write(out/'risk_model.json',dict(shape=world.shape,components=world.components,
                                       schedules=world.schedules,scale=world.scale,
                                       normalization='fixed initial maximum, clipped [0,1]',
                                       known_global_schedule=True))
        write(out/'geometric_feasibility.json',geometric)
        if not geometric['success']:
            write(out/'failure.json',dict(reason='author sampled geometry disconnected',reselected=False))
            return out
        flight = execute(occupancy,start,goal,world,began+1800)
        write(out/'flight.json',flight)
        verify(out,occupancy,start,goal,world,flight,discrepancy)
        write(out/'summary.json',dict(success=flight['success'],failure_reason=flight['failure_reason'],
              scenario='author dense city + deterministic time-varying Gaussian planning risk',
              city_voxels=list(occupancy.shape),occupied_voxels=int(occupancy.sum()),
              occupied_fraction=float(occupancy.mean()),start_voxel=list(start),goal_voxel=list(goal),
              start_m=((np.asarray(start)+.5)*VOXEL_M).tolist(),goal_m=((np.asarray(goal)+.5)*VOXEL_M).tolist(),
              steps=flight['steps'],distance_m=flight['distance_m'],flight_seconds=flight['flight_seconds'],
              path_cost=flight['path_cost'],electromagnetic_cost=flight['electromagnetic_cost'],
              planning_calls=flight['planning_calls'],expanded_nodes=flight['expanded_nodes'],
              planner_runtime_s=flight['planner_runtime_s'],numerical_wall_s=time.monotonic()-began,
              t0_author_max_error=discrepancy,llm_calls=0,gpu=False))
        from .dynamic_city_replay import deliver
        deliver(out)
    except BaseException as exc:
        atomic(out/'failure.json',dict(error=repr(exc),utc=utc(),wall_seconds=time.monotonic()-began))
        raise
    return out


def verify(out,occupancy,start,goal,world,flight,discrepancy):
    path = np.asarray([r['voxel'] for r in flight['trajectory']])
    assert np.array_equal(path[0],start)
    if flight['success']:assert np.array_equal(path[-1],goal)
    assert np.all(np.abs(np.diff(path,axis=0)).sum(axis=1)==1)
    assert all(not occupancy[tuple(point)] for point in path)
    assert np.all(np.diff([r['time_s'] for r in flight['trajectory']])==STEP_SECONDS)
    for plan in flight['plans']:
        snapshot = world.field(plan['time_s'])
        assert digest(snapshot.tobytes())==plan['snapshot_sha256']
        prefix = np.asarray(plan.get('committed_prefix',[]))
        if len(prefix):assert np.array_equal(path[plan['step']:plan['step']+len(prefix)],prefix)
    for row in flight['trajectory']:
        assert float(world.field(row['time_s'])[tuple(row['voxel'])])==row['risk']
    # Check occupied columns are grounded contiguous towers, as generated by author.
    assert not np.any(np.diff(occupancy.astype(np.int8),axis=2)>0)
    dynamic_change = float(np.max(np.abs(world.field(0.)-world.field(30.))))
    assert dynamic_change>1e-4
    write(Path(out)/'verification.json',dict(t0_author_max_error=discrepancy,
          connected_geometry=True,grounded_buildings=True,six_neighbor_moves=True,collision_free=True,
          executed_prefixes_match_saved_plans=True,risk_recomputed_at_execution_time=True,
          max_risk_change_0_to_30_s=dynamic_change,verified_steps=len(path)-1,utc=utc()))
