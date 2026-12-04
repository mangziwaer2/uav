"""Independent method gate and direct 4B RL on the same frozen operators."""
from copy import deepcopy
from pathlib import Path
import argparse
import json
import os
import random
import shutil
import signal
import time
import numpy as np
from . import experiment as flight
from . import scenarios
from .action_interface import prepare as prepare_actions
from .io import ROOT,wire,digest,read,write,atomic,utc,locked_file
from .link import reference_link,SINRLink
from .rl_policy import LocalPolicy,verify_assets

MODEL='Qwen/Qwen3-4B'
REVISION='1cfa9a7208912126459214e8b04321603b3df60c'
DISPLAY_ONLY={'replay.py','replay_layout.py','browser.py','delivery.py'}
OPERATORS=('source_kernel.py','source_search.py','branch_operator.py','corridors.py','corridor_protocol.py',
           'branch_graph.py','fan.py','rrt.py','gp.py','gp_pricing.py','point_gp.py','warning.py','world_planner.py')
PUBLIC_INPUTS=['current noisy total-interference point readings','UAV position/time/flown distance/energy',
    'known 2.5D buildings and goal','causal supported GP and explicit unknown labels',
    'mutually exclusive compressed conditional worlds','public operator evaluations and complete-route catalog']


class LearningStop(BaseException):pass


def template(run_id,mode,seed_base):
    from dataclasses import asdict
    resources=dict(wall_s=4800. if mode=='gate' else 14400.,gpu_wall_s=3600. if mode=='gate' else 10800.,
        flight_s=600.,event_s=180.,request_s=120.,sensor_draws=50000,truth_receivers=12000000,
        source_evaluations=1500000,source_GP_points=4000000,source_diagnostic_receivers=300000,
        evidence_bytes=2*1024**3,owned_memory_MiB=21504 if mode=='gate' else 28672)
    return dict(schema='uav.direct_learning.v1',run_id=run_id,mode=mode,
        purpose='Finite semantic tool actions after OPRO/ReEvo-style evaluated feedback; direct task RL, no project SFT.',
        model=dict(id=MODEL,revision=REVISION,provenance='assets/model_provenance/Qwen3-4B.json'),
        eval_seeds=[seed_base+71*i for i in range(4)],
        train_seeds=[] if mode=='gate' else [seed_base+100000+97*i for i in range(128)],
        resources=resources,context=16384,initial_output=4096,other_output=1536,
        train_window_s=0. if mode=='gate' else 6000.,eval_reserve_s=0. if mode=='gate' else 1800.,
        group_size=4,learning_rate=5e-5,KL_beta=.01,clip_epsilon=.2,
        curriculum_peak_shift_db=[-6.,-3.,0.],curriculum_groups_per_easy_level=1,curriculum_after_warmup=[2,0,1],
        public_input_allowlist=list(PUBLIC_INPUTS),link=asdict(reference_link()),
        training='none' if mode=='gate' else 'direct on-policy group-relative clipped action policy gradient with LoRA; no SFT',
        teacher_calls=0,validation_test_sealed=True,total_call_cap=None,total_token_cap=None)


def load_config(path):
    path=Path(path).resolve();path.relative_to(ROOT);config=read(path)
    expected=template(config.get('run_id',''),config.get('mode','gate'),1)
    if set(config)!=set(expected) or config['schema']!='uav.direct_learning.v1':raise ValueError('invalid learning configuration')
    import re
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{2,63}',config['run_id']) or config['mode'] not in ('gate','train'):raise ValueError('new learning run name and gate/train mode required')
    if re.search(r'(?:^|_)P(?:[0-9]|1[0-5])(?:$|[-_])',config['run_id'],re.I):raise ValueError('old budgets remain closed')
    if config['model']!=expected['model']:raise ValueError('this contract pins the official cached 4B revision')
    if config['public_input_allowlist']!=PUBLIC_INPUTS or config['teacher_calls']!=0:raise ValueError('causal public inputs only; no teacher in this contract')
    if config['context']!=16384 or config['initial_output']!=4096 or config['other_output']!=1536:raise ValueError('registered single-request limits changed')
    seeds=config['eval_seeds']+config['train_seeds']
    if len(config['eval_seeds'])!=4 or len(seeds)!=len(set(seeds)) or any(type(s) is not int or not 0<s<2**32 or s in (701,709,1601,1607,1609,1613,1619,1621) for s in seeds):raise ValueError('distinct new integer train/development seeds required')
    if config['group_size']!=4 or config['learning_rate']!=5e-5 or config['KL_beta']!=.01 or config['clip_epsilon']!=.2:raise ValueError('unregistered optimizer change')
    warmup=config['curriculum_groups_per_easy_level'];cycle=config['curriculum_after_warmup']
    if (config['curriculum_peak_shift_db']!=[-6.,-3.,0.] or type(warmup) is not int or not 0<=warmup<=16 or
        type(cycle) is not list or not 3<=len(cycle)<=16 or any(type(x) is not int or not 0<=x<=2 for x in cycle) or
        set(cycle)!={0,1,2}):raise ValueError('declare a finite curriculum covering all three difficulty levels')
    if set(config['resources'])!=set(expected['resources']) or any(type(v) not in (float,int) or not np.isfinite(v) or v<=0 for v in config['resources'].values()):raise ValueError('finite positive resource declarations required')
    if config['mode']=='train' and (not config['train_seeds'] or config['train_window_s']<=0 or config['eval_reserve_s']<900):raise ValueError('training pool, time window and evaluation reserve required')
    if config['mode']=='gate' and (config['train_seeds'] or config['train_window_s']!=0):raise ValueError('gate does not train')
    if config['total_call_cap'] is not None or config['total_token_cap'] is not None or not config['validation_test_sealed']:raise ValueError('no total call/token cap; sealed validation/test remain excluded')
    r=config['resources']
    if not r['request_s']<=r['event_s']<=r['flight_s']<=r['wall_s'] or r['gpu_wall_s']>r['wall_s']:raise ValueError('inconsistent resource time limits')
    SINRLink(**config['link'])
    metadata=read(ROOT/config['model']['provenance'])
    if (metadata['model'],metadata['revision'])!=(MODEL,REVISION):raise ValueError('4B provenance mismatch')
    return config


def curriculum_level(config,group):
    warmup=2*config['curriculum_groups_per_easy_level']
    return (group//config['curriculum_groups_per_easy_level'] if group<warmup else
            config['curriculum_after_warmup'][(group-warmup)%len(config['curriculum_after_warmup'])])


def contract_text(config):
    """Readable contract for a new configuration; exact numbers live in JSON."""
    variants=('strong numeric GP/world, free JSON 4B, finite-action 4B' if config['mode']=='gate' else
              'strong numeric GP/world, same-protocol 4B before/after direct RL')
    return '\n'.join([
        '# '+config['run_id']+'：独立'+('接口对照' if config['mode']=='gate' else '4B直接RL')+'合同','',
        '本页与同名JSON共同构成新合同。研究目的、模型身份、精确种子列表、链路和全部资源数值以JSON为准；二者连同源码/测试/资产元数据在任何模型调用前独立冻结。旧预算不续跑，已有输出不覆盖。','',
        '方法：GP因果预警→LLM初始种群/两次进化控制→自适应四叉树world→LLM节点→优化RRT*完整连接→LLM最终选路→实际飞行。32种群/800源评价、384 RRT*采样及两个底层算子冻结，普通RRT*保留。有限动作域见docs/method.md，原答/校验/实际采用/失败留证，合法模型选择真实执行。',
        '四个新开发场×四方法，共16条登记：'+variants+'。训练池与开发场独立；旧封存验证/测试不读、不生成。场景预验收不按方法胜负筛选，失败即停、不重抽。',
        'actor只看JSON的公开allowlist：因果带噪点测、状态、已知建筑、支持GP/unknown、互斥压缩world和公开工具反馈；完整地图/真源/未来读数/事后回报只属evaluator。固定自然点测不等于固定重规划。',
        'SINR=S/(I+N)，线性功率相加；相对裕量越大越危险。实际已执行位置≤0.05s网格首次失联即停，先于goal。建筑、原已飞＋余程125m、90s与能量始终核。不同world分别整路计价，不逐边拼max。',
        '任务奖励：成功−(T+I)/100，失败额外−1000；失败前缀不称完整低成本。基础设施错误不制造策略标签。无项目SFT/教师/模型下载，无总调用或总token上限。',
        'train模式：同场4个真实回合整组后更新，LoRA r16/alpha32/dropout0、q/v，基座冻结；组相对裁剪动作策略梯度、条件动作KL，精确超参数在JSON。全失败/等回报组不更新。课程按JSON与预定池顺序，不按回报选场。默认容易/中等/原难度循环；P15仅有四场有限到达改善，不保证稳定收益。',
        'train_window_s是新组准入窗口：已准入整组可以随后完成；整体始终受总墙钟/自有worker墙钟/显存/数据预算约束，另预留训练后评估。单请求上下文/输出、事件/单飞上限见JSON。OOM、NaN/Inf、身份/源码变化或超资源即停并保存合法进展，不免费恢复。只管理自有PID。',
        '实际参数更新数、各难度覆盖、到达/失联/其他失败、成功完整J与共同成功场配对、转角和端到端成本分别报告。最终adapter从磁盘重载核同后评估，不按开发成绩选最佳checkpoint。',
        '科学关闭前逐SHA核源码；关闭后原字节封包、导出固定原CSS/800×600回放，真场左/因果GP右/world独立图、全部预警/预览/倒退，真实浏览器截图核验。',''])


def freeze(path):
    config=load_config(path)
    contract=Path(path).with_suffix('.contract.md')
    if not contract.exists():raise ValueError('write the independent human-readable .contract.md before running')
    out=ROOT/'outputs'/config['run_id'];out.mkdir(exist_ok=False)
    paths=[Path(path).resolve(),contract.resolve(),ROOT/'run.py',ROOT/'AGENTS.md',ROOT/'requirements.txt',ROOT/config['model']['provenance'],
           *sorted((ROOT/'src/uav_em').glob('*.py')),*sorted((ROOT/'tests').glob('*.py'))]
    hashes={}
    for source in paths:
        if source.name in DISPLAY_ONLY:continue
        name=str(source.relative_to(ROOT));hashes[name]=digest(source.read_bytes())
        target=out/'frozen_source'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())
    (out/'contract.md').write_bytes(contract.read_bytes())
    write(out/'registration.json',dict(utc=utc(),config=config,implementation=hashes,
        contract_sha256=digest(contract.read_bytes()),operators={n:digest((ROOT/'src/uav_em'/n).read_bytes()) for n in OPERATORS},
        registered_eval_variants=['numeric_gp','numeric_world','freeform','structured'] if config['mode']=='gate' else ['numeric_gp','numeric_world','base_4b','rl_4b'],
        registered_eval_flights=16,training_GPU_s=0 if config['mode']=='gate' else 'within owned GPU wall',
        project_SFT=False,teacher_calls=0,old_budgets_reopened=False))
    write(out/'started.json',dict(unix=time.time(),utc=utc()))
    return out,config


def verify(out):
    for name,sha in read(Path(out)/'registration.json')['implementation'].items():
        if digest((ROOT/name).read_bytes())!=sha or digest((Path(out)/'frozen_source'/name).read_bytes())!=sha:raise ValueError('frozen learning source changed: '+name)


class Budget:
    def __init__(self,out,config):
        self.out=Path(out);self.config=config;self.limits=config['resources'];self.started=read(self.out/'started.json')['unix']
        self.last_disk=0.;self.external_stop=False

    def check(self):
        now=time.time()
        if self.external_stop or now-self.started>self.limits['wall_s']:raise LearningStop('owned learning wall/stop condition')
        if now-self.last_disk>10.:
            self.last_disk=now
            if (self.out/'fault_stop.json').exists():raise LearningStop('owned supervisor stopped this run')
            if sum(p.stat().st_size for p in self.out.rglob('*') if p.is_file())>self.limits['evidence_bytes']:raise LearningStop('evidence storage resource exhausted')

    def spend(self,**amounts):
        self.check()
        with locked_file(self.out/'resource_ledger.json') as stream:
            stream.seek(0);text=stream.read();values=json.loads(text) if text else {}
            for key,value in amounts.items():
                if value<0 or (key in self.limits and values.get(key,0)+value>self.limits[key]):raise LearningStop('resource exhausted: '+key)
            for key,value in amounts.items():values[key]=values.get(key,0)+value
            stream.seek(0);stream.truncate();json.dump(values,stream);stream.flush()


class Actor:
    def __init__(self,policy,budget,key,variant,collect,offset,deadline):
        self.policy=policy;self.budget=budget;self.key=key;self.variant=variant;self.collect=collect;self.offset=offset;self.deadline=deadline
        self.attempt=0;self.choices=None;self.records=[]

    def prepare(self,phase,messages):
        messages=flight.add_link_facts(messages)
        if self.variant=='freeform':self.choices=None;return messages
        messages,self.choices=prepare_actions(phase,messages,int(digest((self.key,phase,self.offset))[:8],16))
        return messages

    def __call__(self,phase,messages):
        self.attempt+=1;self.budget.check()
        name=f'{self.variant}_{self.key}_{phase}_a{self.attempt:04d}_s{self.offset:03d}'
        seed=int(digest((self.key,phase,self.attempt,self.offset))[:8],16)
        request=dict(model=MODEL,base_revision=REVISION,policy_step=self.policy.step,messages=messages,seed=seed,
            max_tokens=4096 if phase=='initial' else 1536,mode=self.variant,phase=phase)
        write(self.budget.out/'requests'/(name+'.json'),request)
        receipt=dict(utc=utc(),request_sha256=digest(request));began=time.perf_counter()
        self.budget.spend(request_attempts=1)
        try:
            result,record=self.policy.generate(messages,self.choices,seed=seed,temperature=1. if self.collect else .7,
                max_tokens=request['max_tokens'],deadline=min(self.deadline,time.perf_counter()+self.budget.limits['request_s']),collect=self.collect)
            receipt.update(result)
            if record is not None:
                self.records.append(record);receipt['old_action_logp']=record['old_logp'];receipt['stochastic_positions']=record['stochastic_positions']
            self.budget.spend(completed_model_requests=1,prompt_tokens=result['prompt_tokens'],completion_tokens=result['completion_tokens'])
        except BaseException as exc:
            receipt.update(error=type(exc).__name__+': '+str(exc),model_generate_invoked=self.policy.model_generate_invoked,wall_seconds=time.perf_counter()-began)
            if self.policy.last_ids is not None:
                partial=self.policy.last_ids[0,self.policy.last_prompt_size:].tolist()
                receipt.update(partial_content=self.policy.tokenizer.decode(partial,skip_special_tokens=True),partial_completion_tokens_lower_bound=len(partial))
            write(self.budget.out/'receipts'/(name+'.json'),receipt)
            if isinstance(exc,LearningStop):raise
            if 'registered context exceeded' in str(exc) and self.variant!='freeform':raise LearningStop('structured packet exceeds context; no training label') from exc
            if any(reason in str(exc) for reason in ('registered context exceeded','model request wall exhausted','complete action exceeds registered output')):
                raise RuntimeError('policy request/context resource stop') from exc
            raise LearningStop('model/backend error; no policy failure label: '+str(exc)) from exc
        receipt['wall_seconds']=time.perf_counter()-began;write(self.budget.out/'receipts'/(name+'.json'),receipt)
        return result['content']


class Run:
    def __init__(self,path):
        self.path=Path(path).resolve();self.config=load_config(path);self.out=ROOT/'outputs'/self.config['run_id']
        self.budget=Budget(self.out,self.config);self.policy=None;self.manifest={};self.episode_rows=[]
        self.eval_specs=self.specs(self.config['run_id']+'-dev',self.config['eval_seeds'])
        self.train_specs=list(self.specs(self.config['run_id']+'-trainpool',self.config['train_seeds']).values())
        self.current_actors=[];self.variant=None;self.collect=False;self.offset=0
        flight.OUT=self.out;flight.LIMITS=self.config['resources'];flight.LINK=SINRLink(**self.config['link']);flight.REFERENCE=flight.LINK.reference
        flight.SPECS=deepcopy(self.eval_specs);flight.SCENES=tuple(self.eval_specs)
        flight.LABELS=dict(numeric_gp='强数值GP',numeric_world='强数值world',llm='4B主线')
        flight.start=self.budget.check;flight.spend=self.budget.spend
        flight.actor_for=self.actor

    @staticmethod
    def specs(name,seeds):
        result=scenarios.scene_specifications(name,seeds)
        for spec in result.values():
            if spec['seed']%3==0:
                rng=np.random.default_rng(spec['seed']+711)
                spec['sources'].append(dict(id='S3',center=[float(rng.uniform(95,98)),float(rng.uniform(67,70))],
                    sigma=float(rng.uniform(3.,4.)),peak_dbm=float(rng.uniform(-72.,-69.5)),velocity=[0.,0.]))
        return result

    def actor(self,key,deadline):
        if self.policy is None:raise RuntimeError('numerical arms must not request a model')
        actor=Actor(self.policy,self.budget,key,self.variant,self.collect,self.offset,deadline);self.current_actors.append(actor)
        return actor

    def episode(self,scene,variant,folder,*,collect=False,offset=0,show=False):
        self.budget.check();self.variant=variant;self.collect=collect;self.offset=offset;self.current_actors=[]
        flight.OUT=self.out/'episodes'/folder;flight.OUT.mkdir(parents=True,exist_ok=True)
        arm=variant if variant in ('numeric_gp','numeric_world') else 'llm'
        key=scene+'_'+arm
        write(flight.OUT/'claims'/(key+'.json'),dict(utc=utc(),variant=variant,policy_step=0 if self.policy is None else self.policy.step))
        record=flight.flight(scene,arm);relative=str((flight.OUT/'flights'/(key+'.json')).relative_to(self.out))
        row=dict(scene=scene,variant=variant,file=relative,policy_step=0 if self.policy is None else self.policy.step,
                 arrived=record['metrics']['arrived'],reward=record['metrics']['reward'],metrics=record['metrics'],failure=record['failure'])
        with (self.out/'episode_summary.jsonl').open('ab') as stream:stream.write(wire(row)+b'\n');stream.flush()
        self.episode_rows.append(row)
        atomic(self.out/'progress.json',dict(stage=variant,last_scene=scene,episode_stop=row['metrics']['stop'],
            recorded_episodes=len(self.episode_rows),optimizer_updates=0 if self.policy is None else self.policy.step,utc=utc()))
        if show:
            label=dict(numeric_gp='强数值GP',numeric_world='强数值world',freeform='4B·原自由JSON接口',structured='4B·有限语义动作',base_4b='4B·RL前',rl_4b='4B·直接RL后')[variant]
            self.manifest.setdefault(variant,dict(label=label,files=[]))['files'].append(relative)
            atomic(self.out/'replay_inputs.json',self.manifest)
        print('Episode',scene,variant,record['metrics']['stop'],record['metrics']['T_plus_I'],flush=True)
        return dict(row,policy_records=[r for actor in self.current_actors for r in actor.records])

    def preflight(self):
        flight.OUT=self.out;flight.SCENES=tuple(self.eval_specs);flight.preflight()
        # Hardest training level must have a legal fixed-menu channel. The
        # easier levels only reduce power; no policy score selects environments.
        if self.train_specs:
            reports=[]
            for spec in self.train_specs:
                self.budget.check();world=scenarios.LocalWorld(spec);clear=0
                for route in flight.menu_routes([10.,50.],flight.NOMINAL):
                    if not flight.legal(route,[10.,50.],0.,0.):continue
                    xy,times,_=flight.gp.receivers(route,0.,step=.05);self.budget.spend(truth_receivers=len(times))
                    clear+=not any(flight.LINK.outage(world.truth(p,float(t))) for p,t in zip(xy,times))
                reports.append(dict(scene=spec['scene'],clear_routes=clear))
                if not clear:
                    write(self.out/'train_preflight.json',dict(accepted=False,scenes=reports));raise LearningStop('fixed training pool has no clear channel; no redraw')
            write(self.out/'train_preflight.json',dict(accepted=True,scenes=reports,algorithm_winner_used=False))

    def checkpoint(self):
        if self.policy is None or not self.policy.training_enabled:return
        root=self.out/'adapters';root.mkdir(exist_ok=True);pending=root/'pending';latest=root/'latest';previous=root/'previous'
        if pending.exists():raise RuntimeError('unexpected pending checkpoint; retain it')
        self.policy.save(pending)
        if previous.exists():shutil.rmtree(previous)
        if latest.exists():latest.rename(previous)
        pending.rename(latest)
        if previous.exists():shutil.rmtree(previous)

    def execute(self):
        verify(self.out);self.preflight()
        for scene in self.eval_specs:
            for variant in ('numeric_gp','numeric_world'):self.episode(scene,variant,'references',show=True)
        metadata=read(ROOT/self.config['model']['provenance'])
        atomic(self.out/'progress.json',dict(stage='verify_4B_assets',utc=utc()))
        verify_assets(metadata,self.out/'assets_verified.json',self.budget.check)
        self.policy=LocalPolicy(metadata,self.config['resources'],self.budget.check,training=self.config['mode']=='train')
        write(self.out/'model_identity.json',dict(model=MODEL,revision=REVISION,parameters=self.policy.base_parameters,
            trainable_parameters=self.policy.trainable_parameters,thinking=False,SFT=False,
            GPU=self.policy.torch.cuda.get_device_name(0),CUDA=self.policy.torch.version.cuda,dtype='bfloat16'))
        if self.config['mode']=='gate':
            for variant in ('freeform','structured'):
                for scene in self.eval_specs:self.episode(scene,variant,variant,show=True)
        else:
            for scene in self.eval_specs:self.episode(scene,'base_4b','base_4b',show=True)
            # Exercise the longest actual public evaluation packet without an
            # optimizer step. No task return or hidden field enters this check.
            public_requests=[read(p) for p in (self.out/'requests').glob('base_4b_*.json')]
            if not public_requests:raise LearningStop('no public base packet for gradient preflight')
            def prompt_length(request):
                return len(self.policy.tokenizer.apply_chat_template(request['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=False))
            request=max(public_requests,key=prompt_length)
            options=[wire(row['action']).decode() for row in json.loads(request['messages'][-1]['content'])['public']['offered_actions']]
            write(self.out/'gradient_preflight.json',self.policy.gradient_preflight(request['messages'],options))
            began=time.perf_counter();group=0;durations=[]
            while time.perf_counter()-began<self.config['train_window_s']:
                self.budget.check()
                elapsed=time.time()-self.budget.started
                reserve=self.config['eval_reserve_s']+max(180.,2.*max(durations[-2:] or [180.]))
                if self.config['resources']['gpu_wall_s']-elapsed<reserve:break
                level=curriculum_level(self.config,group)
                spec=deepcopy(self.train_specs[group%len(self.train_specs)]);scene=f'{self.config["run_id"]}-g{group:04d}'
                spec['scene']=scene
                for source in spec['sources']:source['peak_dbm']+=self.config['curriculum_peak_shift_db'][level]
                flight.SPECS[scene]=spec;start=time.perf_counter()
                episodes=[self.episode(scene,'train',f'train/g{group:04d}/s{sample}',collect=True,offset=sample+1) for sample in range(self.config['group_size'])]
                update=self.policy.update(episodes,self.config['KL_beta']);update.update(group=group,level=level,peak_shift_db=self.config['curriculum_peak_shift_db'][level])
                self.checkpoint()
                with (self.out/'training_trace.jsonl').open('ab') as stream:stream.write(wire(update)+b'\n');stream.flush()
                print('RL update',json.dumps(update,ensure_ascii=False),flush=True)
                atomic(self.out/'progress.json',dict(stage='training',last_update=update,recorded_episodes=len(self.episode_rows),utc=utc()))
                durations.append(time.perf_counter()-start);group+=1
                del episodes
            self.checkpoint()
            latest=self.out/'adapters/latest';final=self.out/'adapters/final';final.mkdir(exist_ok=True)
            for path in latest.iterdir():
                if path.name!='optimizer_state.pt':shutil.copyfile(path,final/path.name)
            write(self.out/'adapter_reload.json',self.policy.reload_delivery(final))
            for scene in self.eval_specs:self.episode(scene,'rl_4b','rl_4b',show=True)
        verify(self.out)
        return dict(source_hashes_verified_before_closure=True,mode=self.config['mode'],registered_eval_flights=16,
            recorded_eval_flights=sum(len(v['files']) for v in self.manifest.values()),
            training_episodes=sum(r['variant']=='train' for r in self.episode_rows),
            optimizer_updates=0 if self.policy is None else self.policy.step,SFT=False,teacher_calls=0)


def worker(path):
    run=Run(path)
    def stop(signum,frame):run.budget.external_stop=True;raise LearningStop('owned supervisor signal')
    signal.signal(signal.SIGUSR1,stop);error=None;result={}
    try:result=run.execute()
    except LearningStop as exc:error=dict(type=type(exc).__name__,message=str(exc),infrastructure_or_budget=True)
    except Exception as exc:
        import traceback;traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    finally:
        try:
            if error or not (run.out/'adapters/latest').exists():run.checkpoint()
        except Exception as exc:
            error=error or dict(type=type(exc).__name__,message='checkpoint: '+str(exc))
        write(run.out/'worker_finished.json',dict(result=result,error=error,utc=utc(),resources=read(run.out/'resource_ledger.json') if (run.out/'resource_ledger.json').exists() else {}))
    if error:raise SystemExit(1)


def finish(out):
    """Post-process after worker/GPU closure. Does not resume any flight."""
    from .replay import records,export
    from .browser import audit
    from .delivery import public_data,seal
    out=Path(out);registration=read(out/'registration.json');config=registration['config']
    values,_=records(out);review=export(out);audit(out,review)
    requests={p.name:read(p) for p in (out/'requests').glob('*.json')}
    receipts={p.name:read(p) for p in (out/'receipts').glob('*.json')}
    matches={}
    for name,request in requests.items():
        receipt=receipts.get(name,{})
        if 'content' in receipt:matches[(request['mode'],request['phase'],digest(request['messages']),receipt['content'])]=name
    verified=0;events=0;arms={}
    for scene,methods in values.items():
        for variant,r in methods.items():
            s=arms.setdefault(variant,dict(registered=4,recorded=0,arrived=0,link_lost=0,events=0,
                complete_J={},failures=[],selected_risk_min=0))
            s['recorded']+=1;s['arrived']+=r['metrics']['arrived'];s['link_lost']+=r['metrics']['link_lost']
            if r['metrics']['arrived']:s['complete_J'][scene]=r['metrics']['T_plus_I']
            else:s['failures'].append(dict(scene=scene,stop=r['metrics']['stop'],prefix_J=r['metrics']['prefix_T_plus_I'],failure=r['failure']))
            for e in r['events']:
                s['events']+=1;events+=1
                if e['selected_by']=='llm':
                    adopted=[a for a in e['evidence'] if a.get('adopted')]
                    assert [a['phase'] for a in adopted]==['initial','evolve','evolve','nodes','select']
                    for action in adopted:
                        key=(variant,action['phase'],digest(action['messages']),action['reply'])
                        assert key in matches,(variant,action['phase']);verified+=1
                    assert e['source_control']['evaluations']==800
                    row=next(c for c in e['candidates'] if c['id']==e['selected'])
                    objective=(lambda c:c['proxy']) if e['adaptive_worlds'] else (lambda c:c['outlook']['window']['J_marginal_q90'])
                    s['selected_risk_min']+=objective(row)<=min(objective(c) for c in e['candidates'])+1e-7
    progress={}
    for path in out.glob('episodes/**/event_progress/*.json'):
        parts=path.relative_to(out/'episodes').parts;variant=parts[0]
        if variant=='train':continue
        actions=read(path)['evidence'];s=progress.setdefault(variant,dict(attempts=0,accepted=0,adopted_inside_events=0))
        s['attempts']+=len(actions);s['accepted']+=sum(a.get('accepted',False) for a in actions);s['adopted_inside_events']+=sum(a.get('adopted',False) for a in actions)
    pairs={}
    compared=('structured','freeform') if config['mode']=='gate' else ('rl_4b','base_4b')
    if all(a in arms for a in compared):
        left,right=(arms[a]['complete_J'] for a in compared);common=sorted(set(left)&set(right))
        a=sum(left[s] for s in common);b=sum(right[s] for s in common)
        pairs=dict(comparison=compared,common_success_scenes=common,new_full_J=a,reference_full_J=b,
            relative_change_percent=100*(a/b-1) if b else None)
    public=public_data(out,review)
    result=dict(arms=arms,stage_progress=progress,complete_only_pair=pairs,
        verified_actual_model_actions=verified,events=events,public_data=public,
        training=read(out/'worker_finished.json'),closure=read(out/'closed.json'),
        stable_generalization_or_safety_optimality_claimed=False)
    (review/'learning_results.json').write_bytes(wire(result))
    lines=['# '+config['run_id']+' · '+('有限语义动作对照' if config['mode']=='gate' else '4B直接RL'),'',
        '[回放](index.html) · [详细结果](learning_results.json) · [因果候选核验](scientific_audit.json) · [真实浏览器](browser_audit.json) · [冻结合同](../'+out.name+'/contract.md)','',
        '| 方法 | 到达/登记 | 失联 | 完整事件 | 全部四场成功时J合计 |','|---|---:|---:|---:|---:|']
    for variant,s in arms.items():
        score=f"{sum(s['complete_J'].values()):.6f}" if s['arrived']==4 else '—'
        lines.append(f"| {variant} | {s['arrived']}/4 | {s['link_lost']} | {s['events']} | {score} |")
    lines+=['','只在共同成功场比较完整J；失败前缀不是低成本成功。'+json.dumps(pairs,ensure_ascii=False),
        '', '动作域是公开的有限语义候选，模型实际生成完整JSON；底层DE/分岔/RRT不变。菜单/语法约束改善可执行性，不自动证明模型推理或实际飞行收益。局部GP风险作为明确可核取舍，与完整条件world风险分列。',
        '', '本地官方Qwen3-4B，非思考，SFT=0、教师调用=0。训练使用独立随机小局部源；完整图/真源/未来读数只在环境评价，不进actor。独立开发源/噪声仍使用相同建筑，不称跨地图或封存测试泛化。',
        '', ('本轮只做接口门槛对照，没有参数更新。' if config['mode']=='gate' else '参数更新只发生在完整组回合之后：组相对裁剪动作策略梯度，LoRA q/v，实际成功−J/100、失败额外−1000；全失败组不以较短失败前缀作正向信号。条件动作KL约束引用基座，不是SFT或教师蒸馏。训练阶段与资源、实际更新数见详细结果。'),
        '', '原输入、真实回复、校验、采用、失败、实际奖励与源码完整保留；公开JSONL不是自动合格的教师标签。']
    (review/'README.md').write_text('\n'.join(lines)+'\n')
    preferred='structured' if config['mode']=='gate' else 'rl_4b'
    (review/'combined.html').write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=index.html?arm='+preferred+'"><a href="index.html?arm='+preferred+'">回放</a>')
    seal(out)
    pointer=dict(replay=str((review/'index.html').relative_to(ROOT)),evidence=str(out.relative_to(ROOT)),
        phase=config['mode']+' closed',model=MODEL,default_arm=preferred,budget_closed=True)
    atomic(ROOT/'outputs/current/pointer.json',pointer)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args();worker(args.config)
