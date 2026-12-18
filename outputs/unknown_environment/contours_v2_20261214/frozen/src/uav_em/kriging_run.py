"""Registered CPU-only single-UAV GP/ordinary-kriging comparison and saved GIFs."""
from pathlib import Path
import math
import re
import time
import numpy as np

from .io import ROOT, read, write, digest, utc
from . import experiment as env
from .kriging import fit_ordinary
from .mission import fit, geometry, settings
from .point_gp import space_time_kernel
from .gp import PRIOR_DBM
from .power import canonical_history
from .runtime import Budget

METHODS=('numeric_gp','ordinary_kriging')


def freeze(run_id,seed):
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{2,63}',run_id):raise ValueError('fresh simple run ID required')
    used={701,709,1601,1607,1609,1613,1619,1621}
    for row in read(ROOT/'assets/history/closed_runs.json')['runs']:
        used.update(row.get('eval_seeds',[])+row.get('train_seeds',[]))
    for p in (ROOT/'outputs').glob('*/registration.json'):
        c=read(p).get('contract',{});used.update(c.get('seeds',[]))
        if 'seed' in c:used.add(c['seed'])
    if seed in used or not 0<seed<2**32:raise ValueError('new unsealed seed required')
    limits=dict(wall_s=1800.,flight_s=600.,event_s=180.,sensor_draws=182,
        truth_receivers=2_000_000,evidence_bytes=180_000_000,gpu_wall_s=0.,owned_memory_MiB=0)
    out=ROOT/'outputs'/run_id;out.mkdir(exist_ok=False)
    contract=dict(schema='uav.kriging_comparison.v1',run_id=run_id,seed=seed,utc=utc(),
        methods=list(METHODS),scene='one fixed new synthetic_dynamic_v1; no redraw',
        distinction='fixed known mean GP = simple kriging; ordinary kriging estimates unknown constant mean with extra variance',
        identical=['space-time kernel','causal history rules','noise per natural sample','support criterion',
            'warning thresholds','single-UAV public branch/all legal nodes/optimized RRT','125m/90s/5mps/1Hz'],
        support='ordinary drift never promotes unknown; common frozen window within each event; unknown rejects, tail unpriced',
        objective='L + integral(P/P_ref ds), linear power; complete success and failure prefix separated',
        motion='existing constant-speed point mass; instantaneous heading change at waypoints; not finite-acceleration validation',
        actor_allowlist=['current noisy executed-point total interference','own state and known buildings/goal','causal posterior/derivatives'],
        forbidden=['true field/sources','future actual samples','other method trajectories','replay'],
        resources=limits,rrt_samples_per_event=384,model_requests=0,input_tokens=0,output_tokens=0,
        training=False,GPU_s=0,old_budgets_reopened=False,
        clock='simulation pauses during compute; compute wall separately reported',
        stop='preflight reject, actual first outage, goal, mission cap, wall/storage/tool failure; preserve all outcomes')
    paths=[ROOT/'run.py',ROOT/'AGENTS.md',ROOT/'requirements.txt',ROOT/'docs/kriging_trial.md',
        *sorted((ROOT/'src/uav_em').glob('*.py')),*sorted((ROOT/'tests').glob('*.py'))]
    hashes={}
    for p in paths:
        name=str(p.relative_to(ROOT));data=p.read_bytes();hashes[name]=digest(data)
        q=out/'frozen_source'/name;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(data)
    write(out/'registration.json',dict(contract=contract,implementation=hashes))
    write(out/'started.json',dict(utc=utc(),unix=time.time()))
    return out,dict(resources=limits)


def equivalence_audit(record):
    """Independent linear-system simple kriging on saved identical causal histories."""
    h=canonical_history(record['relative_observations'],env.REFERENCE)
    results=[];s=settings()[2]
    for count in sorted({min(len(h),x) for x in (1,5,10,len(h))}):
        if not count:continue
        rows=h[:count];now=rows[-1]['time_seconds']
        xy=np.array([p['position_m'] for p in rows]);ts=np.array([p['time_seconds'] for p in rows])
        y=np.array([p['interference_dbm'] for p in rows])
        q=geometry().grid().reshape(-1,2);qt=np.full(len(q),now+2.)
        K=space_time_kernel(xy,ts,xy,ts,s)+np.eye(len(rows))*s.measured_error_db**2
        k=space_time_kernel(xy,ts,q,qt,s);weights=np.linalg.solve(K,k)
        mean=PRIOR_DBM+weights.T@(y-PRIOR_DBM)
        variance=s.unknown_error_db**2-np.sum(weights*k,axis=0)
        mu,sd,codes=fit(rows,now).predict(q,qt)
        a=float(np.max(np.abs(mu-mean)));b=float(np.max(np.abs(sd**2-variance)))
        if max(a,b)>1e-8:raise RuntimeError('simple kriging equivalence failure')
        ordinary=fit_ordinary(rows,now);om,os,oc=ordinary.predict(q,qt)
        if not np.array_equal(oc,codes):raise RuntimeError('ordinary drift changed support')
        results.append(dict(samples=count,now_s=now,lead_s=2.,queries=len(q),
            maximum_mean_difference_db=a,maximum_variance_difference_db2=b,
            ordinary_estimated_mean_dbm=ordinary.mean_dbm,unknown=int(sum(codes==2)),
            ordinary_promoted_unknown=0,ordinary_extra_variance_min=float(np.min(os**2-sd**2))))
    return results


def run(run_id,seed):
    from .scenarios import dynamic_specifications
    from .link import reference_link
    from .gif_replay import export
    out,config=freeze(run_id,seed);budget=Budget(out,config)
    names=('OUT','LIMITS','SPECS','SCENES','LINK','REFERENCE','FORECAST_ENABLED','PLANNER_MODE',
           'NUMERIC_NODE_POLICY','start','spend','LABELS')
    old={k:getattr(env,k) for k in names};records=[];error=None;began=time.perf_counter()
    try:
        env.OUT=out;env.LIMITS=config['resources'];env.SPECS=dynamic_specifications(run_id,[seed]);env.SCENES=tuple(env.SPECS)
        env.LINK=reference_link();env.REFERENCE=env.LINK.reference;env.FORECAST_ENABLED=False
        env.PLANNER_MODE='nodes_only';env.NUMERIC_NODE_POLICY='all_offered';env.start=budget.check;env.spend=budget.spend
        env.LABELS=dict(numeric_gp='Fixed-mean GP / simple kriging',ordinary_kriging='Ordinary space-time kriging')
        write(out/'private_scenarios.json',env.SPECS);env.preflight()
        for method in METHODS:
            record=env.flight(env.SCENES[0],method,posterior_factory=fit if method=='numeric_gp' else fit_ordinary)
            record['estimator_label']=env.LABELS[method];record['schema']='uav.kriging_flight.v1'
            # env.flight has already saved the immutable raw record.
            records.append(record)
            export(record,out/(method+'.gif'))
            print(method,record['metrics']['stop'],record['metrics']['length_m'],record['failure'],flush=True)
            budget.check()
        write(out/'simple_kriging_equivalence.json',dict(
            same_history_checks={r['arm']:equivalence_audit(r) for r in records},
            independent_equations=True,simple_kriging_is_not_a_third_distinct_algorithm=True))
        write(out/'replay_inputs.json',{r['arm']:dict(label=r['estimator_label'],
            files=[f'flights/{r["case"]}_{r["arm"]}.json']) for r in records})
        write(out/'results.json',dict(arms={r['arm']:r['metrics'] for r in records},
            failures={r['arm']:r['failure'] for r in records},total_wall_s=time.perf_counter()-began))
        lines=['# 单机GP / ordinary Kriging数值回放','',
            '同一动态新场；固定均值GP等价simple Kriging，另一组仅改变未知常数均值假设并计其方差。LLM/GPU/训练为0。','',
            '| 方法/回放 | 结局 | 航程m | 完整J | 失败前缀J | 航时s | 计算墙钟s |',
            '|---|---|---:|---:|---:|---:|---:|']
        for r in records:
            m=r['metrics'];complete=m['full_L_plus_power_ds'];prefix=m['prefix_L_plus_power_ds']
            lines.append(f"| [{r['estimator_label']}]({r['arm']}.gif) | {m['stop']} | {m['length_m']:.2f} | {complete if complete is not None else '—'} | {prefix if prefix is not None else '—'} | {m['T']:.2f} | {m['compute_wall_s']:.2f} |")
        lines+=['','左图真场/真实源仅评估，右图为当时因果估计，灰色未知；显示公共分岔节点与采用完整路线。',
            '两组支持规则相同，没有通过扩大支持范围增加风险可计价区。原固定goal公共分岔与优化RRT*真实调用。',
            '普通点测不自动重规划；只有因果预警触发。计算期间仿真暂停，瞬时航点转向的既有恒速点质体不构成实机动态安全验证。',
            '单场工程开发，不称ordinary Kriging改善了外推或成功率；失败前缀不和成功完整J直接比较。']
        (out/'README.md').write_text('\n'.join(lines)+'\n')
        for name,sha in read(out/'registration.json')['implementation'].items():
            if digest((ROOT/name).read_bytes())!=sha:raise RuntimeError('frozen source changed during run: '+name)
    except BaseException as exc:
        error=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        write(out/'closed.json',dict(utc=utc(),error=error,recorded=len(records),training=False))
        for k,value in old.items():setattr(env,k,value)
    print(out,flush=True);return out
