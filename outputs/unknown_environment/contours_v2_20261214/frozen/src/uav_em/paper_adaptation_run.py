"""Independent paper-component adaptation: unchanged GP, path-loss field, GIFs."""
import re
import time
import numpy as np

from .io import ROOT,read,write,digest,utc
from .runtime import Budget
from . import experiment as env
from .radio_world import specification,RadioWorld
from .paper_information import augment

ARMS=('numeric_gp','paper_information')


def freeze(run_id,seed):
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{2,63}',run_id):raise ValueError('fresh simple run ID required')
    used={701,709,1601,1607,1609,1613,1619,1621}
    for row in read(ROOT/'assets/history/closed_runs.json')['runs']:
        used.update(row.get('eval_seeds',[])+row.get('train_seeds',[]))
    for p in (ROOT/'outputs').glob('*/registration.json'):
        c=read(p).get('contract',{});used.update(c.get('seeds',[]))
        if 'seed' in c:used.add(c['seed'])
    if seed in used or not 0<seed<2**32:raise ValueError('new unsealed seed required')
    limits=dict(wall_s=1200.,flight_s=300.,event_s=120.,sensor_draws=182,
        truth_receivers=2_000_000,evidence_bytes=180_000_000,gpu_wall_s=0.,owned_memory_MiB=0)
    out=ROOT/'outputs'/run_id;out.mkdir(exist_ok=False)
    contract=dict(schema='uav.paper_adaptation.v1',contract_revision=2,run_id=run_id,seed=seed,utc=utc(),registered_arms=list(ARMS),
        scope='Spectrum Surveying propagation, uncertainty target and edge-cost components adapted to a single task; no DRUE',
        scene='one fresh pathloss/Gudmundson fixed sites with dynamic powers; no winner selection/redraw',
        sensing='unchanged own-position noisy total power, 1Hz, paired seed/slot noise, ideal navigation',
        receiver_height='identical to current AircraftConfig altitude (30m), no hardware/altitude change',
        GP='unchanged fixed-mean Matérn3/2 spatial x exponential temporal kernel; same support/noise',
        planner='original full public branch/all legal nodes/384-sample optimized RRT*; optional paper-style short information route',
        control='causal GP warnings only; actual strict first SINR loss every <=.05s; no relaxed outage',
        objective='actual L+linear normalized power integral ds; success complete and failure prefixes separate',
        resources=limits,info_targets_per_event=8,maximum_information_extra_length_m=6.,maximum_information_duration_s=3.,
        model_calls=0,input_tokens=0,output_tokens=0,training=False,GPU_s=0,
        actor_allowlist=['actual own-position noisy total power','own state and known geometry/goal','causal fixed GP'],
        forbidden=['true map/sources','future measurements','other arm state','replay'],
        limitations=['synthetic propagation, flight geometry does not shadow signals','fixed sites, dynamic powers; not moving sources',
            'constant-speed instantaneous waypoint turns','compute clock pauses','one development scene; not dataset test'],
        dataset_provenance='all 42 original maps downloaded separately; no map content used by this actor or field',
        stop='first actual loss/goal/mission cap, wall/storage/numerical/tool error; preserve failures')
    hashes={}
    paths=[ROOT/'run.py',ROOT/'AGENTS.md',ROOT/'requirements.txt',ROOT/'docs/paper_adaptation_trial.md',
        *sorted((ROOT/'src/uav_em').glob('*.py')),*sorted((ROOT/'tests').glob('*.py'))]
    for p in paths:
        name=str(p.relative_to(ROOT));data=p.read_bytes();hashes[name]=digest(data)
        q=out/'frozen_source'/name;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(data)
    write(out/'registration.json',dict(contract=contract,implementation=hashes))
    write(out/'started.json',dict(utc=utc(),unix=time.time()))
    return out,dict(resources=limits)


def run(run_id,seed):
    from .link import reference_link
    from .gif_replay import export
    out,config=freeze(run_id,seed);budget=Budget(out,config)
    names=('OUT','LIMITS','SPECS','SCENES','LINK','REFERENCE','FORECAST_ENABLED','PLANNER_MODE',
        'NUMERIC_NODE_POLICY','start','spend','LABELS')
    old={k:getattr(env,k) for k in names};records=[];error=None;began=time.perf_counter()
    try:
        spec=specification(run_id,seed)
        env.OUT=out;env.LIMITS=config['resources'];env.SPECS={spec['scene']:spec};env.SCENES=(spec['scene'],)
        env.LINK=reference_link();env.REFERENCE=env.LINK.reference;env.FORECAST_ENABLED=False
        env.PLANNER_MODE='nodes_only';env.NUMERIC_NODE_POLICY='all_offered';env.start=budget.check;env.spend=budget.spend
        env.LABELS=dict(numeric_gp='GP task reference',paper_information='GP with paper-style short information detour')
        write(out/'private_scenarios.json',env.SPECS)
        # No output-dependent scene acceptance: retain initial failures as outcomes.
        world=RadioWorld(spec);xy=world.geometry.grid().reshape(-1,2)
        budget.spend(truth_receivers=len(xy)*3)
        coverage=[]
        for clock in (0.,10.,20.):
            db=world.truth(xy,clock)
            if not np.isfinite(db).all():raise ValueError('nonfinite frozen propagation field')
            coverage.append(dict(t=clock,high_fraction=float(np.mean(db>=-80.)),outage_fraction=float(np.mean(env.LINK.outage(db)))))
        write(out/'environment_check.json',dict(coverage=coverage,algorithm_winner_used=False,no_redraw=True,
            initial_margin_db=env.REFERENCE.to_margin(world.truth([10.,50.],0.)),
            note='coverage is descriptive; old ellipse percentage acceptance not applied to the new propagation family'))
        for arm in ARMS:
            record=env.flight(spec['scene'],arm,numeric_modifier=augment if arm=='paper_information' else None)
            records.append(record);export(record,out/(arm+'.gif'))
            print(arm,record['metrics']['stop'],record['metrics']['length_m'],record['failure'],flush=True)
            budget.check()
        write(out/'replay_inputs.json',{r['arm']:dict(label=env.LABELS[r['arm']],
            files=[f'flights/{r["case"]}_{r["arm"]}.json']) for r in records})
        write(out/'results.json',dict(arms={r['arm']:dict(r['metrics'],
            information_attempts=sum('information_decision' in e for e in r['events']),
            information_adoptions=sum(e.get('information_decision',{}).get('selected',False) for e in r['events']),
            reverse_x_m=sum(max(0.,a['xy'][0]-b['xy'][0]) for a,b in zip(r['executed'],r['executed'][1:])))
            for r in records},failures={r['arm']:r['failure'] for r in records},total_wall_s=time.perf_counter()-began))
        lines=['# 论文数值组件适配：保持GP与机载点测','',
            '路径损耗＋Gudmundson阴影＋动态发射功率的新合成场；不是已下载数据集评测。失联条件未放宽。','',
            '| 方法与GIF | 结局 | 航程m | 完整J | 失败前缀J | 航时s | 计算墙钟s |',
            '|---|---|---:|---:|---:|---:|---:|']
        for r in records:
            m=r['metrics'];lines.append(f"| [{env.LABELS[r['arm']]}]({r['arm']}.gif) | {m['stop']} | {m['length_m']:.2f} | {m['full_L_plus_power_ds']} | {m['prefix_L_plus_power_ds']} | {m['T']:.2f} | {m['compute_wall_s']:.2f} |")
        lines+=['','信息组只在原GP事件内提议≤6m额外长度、≤3s前段的小绕行。网格高不确定目标先核支持/风险/完整航程，并比较实际1Hz相位下对任务路线的预期方差缩减。',
            '原完整分岔及全部合法节点保留，优化RRT*每事件384采样。信息路线使用论文式非负网格边代价，属于数值适配，LLM未调用。',
            '当前控制器不保证每次预警都能安全退出；实际首次失联终止，失败原样保留。计算时钟暂停、瞬时航点转向，不称实机动态安全。']
        (out/'README.md').write_text('\n'.join(lines)+'\n')
        for name,sha in read(out/'registration.json')['implementation'].items():
            if digest((ROOT/name).read_bytes())!=sha:raise RuntimeError('frozen source changed during run: '+name)
    except BaseException as exc:
        error=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        write(out/'closed.json',dict(utc=utc(),error=error,recorded=len(records),training=False))
        for k,value in old.items():setattr(env,k,value)
    print(out,flush=True);return out
