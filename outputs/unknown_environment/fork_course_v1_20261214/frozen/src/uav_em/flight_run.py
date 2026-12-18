"""One-command independent flight: register -> scene -> event loop -> GIF.

Online actors use a public-packet inbox serviced by the session orchestrator.
Only that transport waits for responses; numerical arms never call any model.
"""
from pathlib import Path
import json
import math
import re
import time
from . import experiment as env
from . import scenarios
from .io import ROOT,read,write,atomic,digest,utc
from .runtime import template,Budget,Actor,PUBLIC_INPUTS,MODELS
from .planner import ActorInfrastructureError


class OnlineActor:
    def __init__(self,out,budget,key,deadline,tokenizer):
        self.out=out;self.budget=budget;self.key=key;self.deadline=deadline;self.index=0;self.tokenizer=tokenizer
    def prepare(self,phase,messages):
        from .packet import compact,brief_worlds
        return brief_worlds(compact(env.add_link_facts(messages),residual_tables=True))
    def __call__(self,phase,messages):
        self.index+=1;key=f'{self.key}_{self.index:03d}_{phase}'
        tokens=len(self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False))
        cap=4096 if phase=='initial' else 1536
        if tokens+cap>16384:raise ActorInfrastructureError('online packet exceeds registered proxy context')
        request=dict(key=key,phase=phase,messages=messages,packet_sha256=digest(messages),
            max_output_proxy_tokens=cap,input_proxy_tokens=tokens,tokenizer='Qwen3-4B proxy; provider counts unavailable',
            identity='isolated online session subagent; exact provider model ID unavailable',fork_turns='none',
            tools_allowed=False,files_allowed=False,other_context_allowed=False,unix=time.time())
        path=self.out/'online/requests'/(key+'.json');reply=self.out/'online/responses'/(key+'.json')
        write(path,request);atomic(self.out/'online/pending.json',dict(request=str(path.relative_to(self.out)),key=key))
        began=time.perf_counter()
        while not reply.exists():
            self.budget.check()
            if time.perf_counter()>min(self.deadline,began+self.budget.limits['request_s']):
                raise ActorInfrastructureError('online response deadline exceeded; no numerical fallback')
            time.sleep(.25)
        response=read(reply);content=response['content'];size=len(self.tokenizer.encode(content,add_special_tokens=False))
        receipt=dict(request_sha256=digest(request),response=response,wall_s=time.perf_counter()-began,
            output_proxy_tokens=size,provider_usage=None,monetary_cost=None,cost_unobservable=True,
            accepted_transport=size<=cap)
        write(self.out/'online/receipts'/(key+'.json'),receipt)
        if size>cap:raise ActorInfrastructureError('online output exceeds registered proxy limit')
        return content


def freeze(run_id,seed,actor,adapter=None,dtype='auto',gif_only=True,mode='nodes_only'):
    if mode not in ('nodes_only','sources'):raise ValueError('planner mode must be nodes_only or sources')
    if actor not in ('4b','17b','numeric_gp','online'):raise ValueError('unknown flight actor')
    if mode=='sources' and actor=='numeric_gp':raise ValueError('optional LLM source optimization requires a model actor')
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{2,63}',run_id):raise ValueError('fresh simple run name required')
    if seed in (701,709,1601,1607,1609,1613,1619,1621) or not 0<seed<2**32:raise ValueError('fresh positive seed required')
    for r in read(ROOT/'assets/history/closed_runs.json')['runs']:
        if seed in r.get('eval_seeds',[])+r.get('train_seeds',[]):raise ValueError('closed seed is excluded')
    config=template(run_id,'gate',seed)
    if actor=='17b':
        config.update(model=MODELS['Qwen/Qwen3-1.7B'],context=8192,initial_output=1024,other_output=512)
    config['resources'].update(wall_s=14400. if actor=='online' else 3600.,gpu_wall_s=3000.,
        flight_s=13200. if actor=='online' else 2700.,event_s=4500. if actor=='online' else 900.,request_s=900. if actor=='online' else 240.,
        owned_memory_MiB=19456,forecast_receivers=2000000)
    if actor=='17b':config['resources']['owned_memory_MiB']=6144
    if actor=='online':
        config['resources'].update(wall_s=14400.,flight_s=7200.,event_s=1800.,request_s=1200.,gpu_wall_s=0.)
    uses_model=actor in ('online','4b','17b')
    uses_sources=uses_model and mode=='sources'
    out=ROOT/'outputs'/run_id;out.mkdir(parents=True,exist_ok=False)
    contract=dict(schema='uav.dynamic_single_flight.v1',run_id=run_id,seed=seed,actor=actor,
        resources=config['resources'],public_input_allowlist=PUBLIC_INPUTS,context_proxy_tokens=16384,
        initial_output_proxy_tokens=4096,other_output_proxy_tokens=1536,
        model=config['model'] if actor in ('4b','17b') else
              dict(id='isolated session online subagent; provider identity unavailable') if actor=='online' else None,
        planner_mode=mode if uses_model else actor,
        LLM_phases=(['initial','evolve','evolve','nodes'] if uses_sources else ['nodes']) if uses_model else [],
        route_selection_owner='numerical',
        numeric_node_policy='all_offered',
        primary_objective='L + integral(P/P_ref ds); lambda=1; unit=m',
        source_worlds_used_for_routing=False,
        simulation_clock_during_computation='paused; compute wall time recorded separately',
        scene='synthetic_dynamic_v1_not_ray_tracing',
        forecast=None,
        split='one exploratory development scene, no validation/test claim',
        registered_arms=['numeric_gp',actor] if uses_model else [actor],
        source_evaluations_per_event=800 if uses_sources else 0,rrt_samples_per_event=384,online_tools=False,
        actor_world_view='GP-only node packet; optional source feedback is isolated from routing; dense graph uses exact polylines',
        total_call_cap=None,total_token_cap=None,training=False,SFT=False,
        stop='preflight rejection, deadline, invalid transport, asset mismatch, numerical/nonfinite error, resource bound; no redraw/resume')
    contract.update(context_proxy_tokens=config['context'],initial_output_proxy_tokens=config['initial_output'],
                    other_output_proxy_tokens=config['other_output'],inference_dtype=dtype,gif_only=gif_only)
    if adapter:
        folder=Path(adapter).resolve()
        contract['adapter']=dict(folder=str(folder),files={p.name:digest(p.read_bytes()) for p in folder.iterdir() if p.is_file() and p.name!='optimizer_state.pt'})
    paths=[ROOT/'run.py',ROOT/'AGENTS.md',ROOT/'requirements.txt',*sorted((ROOT/'src/uav_em').glob('*.py')),
           *sorted((ROOT/'tests').glob('*.py'))]
    hashes={}
    for p in paths:
        name=str(p.relative_to(ROOT));data=p.read_bytes();hashes[name]=digest(data)
        target=out/'frozen_source'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    write(out/'registration.json',dict(contract=contract,implementation=hashes,utc=utc()))
    (out/'contract.md').write_text('# '+run_id+'\n\n独立动态场完整飞行，合同在任何场生成/模型调用前冻结。\n\n```json\n'+json.dumps(contract,ensure_ascii=False,indent=2)+'\n```\n')
    write(out/'started.json',dict(unix=time.time(),utc=utc()));return out,config


def run(run_id,seed,actor='4b',adapter=None,dtype='auto',gif_only=True,mode='nodes_only'):
    if adapter and actor not in ('4b','17b'):raise ValueError('adapter requires a local model actor')
    out,config=freeze(run_id,seed,actor,adapter,dtype,gif_only,mode);budget=Budget(out,config);policy=None
    env.OUT=out;env.LIMITS=config['resources'];env.SPECS=scenarios.dynamic_specifications(run_id,[seed]);env.SCENES=tuple(env.SPECS)
    from .link import reference_link
    env.LINK=reference_link();env.REFERENCE=env.LINK.reference;env.FORECAST_ENABLED=False;env.PLANNER_MODE=mode
    env.NUMERIC_NODE_POLICY='all_offered'
    env.start=budget.check;env.spend=budget.spend;env.LABELS=dict(numeric_gp='强数值GP',numeric_world='强数值未来world',llm=actor)
    records=[];error=None
    try:
        write(out/'private_scenarios.json',env.SPECS);env.preflight()
        scene=env.SCENES[0]
        arms=['numeric_gp'] if actor in ('online','4b','17b') else [actor]
        for arm in arms:records.append((arm,env.flight(scene,arm)))
        if actor in ('online','4b','17b'):
            if actor=='online':
                from transformers import AutoTokenizer
                from .inference import resolve_model_path
                tok=AutoTokenizer.from_pretrained(str(resolve_model_path(read(ROOT/'assets/model_provenance/Qwen3-4B.json'))),local_files_only=True)
                env.actor_for=lambda key,deadline:OnlineActor(out,budget,key,deadline,tok)
            else:
                from .inference import LocalPolicy,verify_assets
                meta=read(ROOT/config['model']['provenance'])
                verify_assets(meta,out/'assets_verified.json',budget.check)
                policy=LocalPolicy(meta,config['resources'],budget.check,training=False,context=config['context'],dtype=dtype)
                write(out/'inference_profile.json',dict(model=meta['model'],dtype=policy.runtime_dtype,context=config['context'],
                    memory_limit_MiB=config['resources']['owned_memory_MiB'],GPU=policy.torch.cuda.get_device_name(0),batch=1))
                if adapter:write(out/'adapter_loaded.json',policy.load_inference_adapter(adapter))
                config['research']=dict(coordinates=True)
                env.actor_for=lambda key,deadline:Actor(policy,budget,key,deadline)
            records.append((actor,env.flight(scene,'llm')))
        write(out/'replay_inputs.json',{arm:dict(label=arm,files=[f'flights/{r["case"]}_{r["arm"]}.json']) for arm,r in records})
        for name,sha in read(out/'registration.json')['implementation'].items():
            if digest((ROOT/name).read_bytes())!=sha:raise RuntimeError('frozen source changed during flight: '+name)
    except BaseException as exc:
        import traceback;traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    finally:
        if policy is not None:
            del policy
            import torch
            torch.cuda.empty_cache()
        write(out/'closed.json',dict(utc=utc(),error=error,recorded=len(records),training=False,old_budgets_reopened=False))
    if records:
        from .gif_replay import export
        for arm,record in records:export(record,out/(arm+'.gif'))
        write(out/'results.json',dict(arms={a:r['metrics'] for a,r in records},forecast_scores=forecast_scores(records)))
        if not gif_only:
            from .replay import export as html
            from .browser import audit
            review=html(out);audit(out,review)
    if error:raise RuntimeError(str(error))
    print(out,flush=True);return out


def forecast_scores(records):
    result={}
    for arm,r in records:
        rows=r['source_forecasts']
        result[arm]=dict(prequential_points=len(rows),
            future_RMSE_db=math.sqrt(sum((x['old_tree_dbm']-x['measured_dbm'])**2 for x in rows)/len(rows)) if rows else None,
            static_RMSE_db=math.sqrt(sum((x['old_static_tree_dbm']-x['measured_dbm'])**2 for x in rows)/len(rows)) if rows else None,
            scores_only_new_executed_points=True,unvisited_truth_accuracy_claimed=False)
    return result
