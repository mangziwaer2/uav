"""User-authorized same-scene repair with real, isolated local CPU LLM calls."""
import math
import re
import time
from copy import deepcopy
from .io import ROOT,read,write,wire,digest,utc
from .inference import LocalPolicy,resolve_model_path
from .node_protocol import parse_nodes
from .onboard_run import execute
from .onboard_replay import export
from .onboard_audit import verify,timeline,field_comparison
from .radio_world import RadioWorld


def model_messages(public):
    compact=dict(state=[round(public['time_s'],2),*[round(v,2) for v in public['position_m']],round(public['flown_m'],2)],
        obs=[[round(o['t'],2),*[round(v,2) for v in o['xy']],round(o['margin_db'],1)] for o in public['observations'][-4:]],
        nodes=[[n[0],*[round(v,1) for v in n[1]],round(n[4],1)] for n in public['feasible_nodes']],
        actions={str(i):read_action(a)['node_ids'] for i,a in enumerate(public['allowed_actions'].values())},
        notices=[n['type'] for n in public['controller_notifications']])
    return [dict(role='system',content='选UAV分岔节点组合，兼顾短航程和低GP风险。nodes为合法节点ID、坐标、完整路线GP代价。未知不等于安全，数值核最终选路。只返回actions的一个数字编号。'),
        dict(role='user',content=wire(compact).decode())]


def read_action(text):
    import json
    return json.loads(text)


class NodeActor:
    def __init__(self,out,began):
        self.out=out;self.began=began;self.calls=0;self.rows=[]
        self.metadata=read(ROOT/'assets/model_provenance/Qwen3-1.7B.json')
        self.prepare_pinned_snapshot()
        from .cpu_quant import prepare,file_sha
        quant=ROOT/'temp'/(out.name+'_int4_g128')
        previous=ROOT/'outputs/onboard_repair_v4_20261209'
        previous_quant=ROOT/'temp/onboard_repair_v4_20261209_int4_g128'
        reusable=(previous/'closed.json').exists() and (previous_quant/'manifest.json').exists()
        if reusable:
            old=read(previous/'registration.json')['implementation']
            reusable=old.get('src/uav_em/cpu_quant.py')==digest((ROOT/'src/uav_em/cpu_quant.py').read_bytes())
            assets=read(previous/'model_assets.json')
            reusable=reusable and assets['revision']==self.metadata['revision'] and {r['file']:r['sha256'] for r in assets['files']}=={r['file']:r['sha256'] for r in self.metadata['files']}
        if reusable:
            for entry in read(previous_quant/'manifest.json')['entries'].values():
                self.check()
                pairs=[(entry['qfile'],entry['q_sha256']),(entry['scale_file'],entry['scale_sha256'])] if entry['kind']=='int4' else [(entry['file'],entry['sha256'])]
                for name,sha in pairs:
                    if file_sha(previous_quant/name)!=sha:raise ValueError('compressed cache SHA mismatch')
            quant=previous_quant
            write(out/'quant_cache_reuse.json',dict(source=str(quant.relative_to(ROOT)),all_file_SHA_verified=True,
                quantizer_source_identical=True,base_model_SHA_identical=True,LLM_outputs_reused=False))
        else:prepare(resolve_model_path(self.metadata),quant,self.check)
        self.policy=LocalPolicy(self.metadata,{},self.check,context=8192,dtype='float32',device='cpu',threads=2,
            offload_folder=ROOT/'temp'/(out.name+'_cpu_offload'),quant_folder=quant)
        write(out/'model_runtime.json',self.policy.stream_audit)

    def prepare_pinned_snapshot(self):
        """Preserve original assets; repair only mismatched files in a new snapshot."""
        import os
        import shutil
        import urllib.request
        original=resolve_model_path(self.metadata)
        target=ROOT/'temp'/(self.out.name+'_pinned_model_snapshot');target.mkdir()
        changes=[];verified=[]
        def file_sha(path):
            import hashlib
            h=hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
            return h.hexdigest()
        for row in self.metadata['files']:
            self.check();source=original/row['file'];destination=target/row['file']
            if file_sha(source)==row['sha256']:
                try:os.link(source,destination)
                except OSError:shutil.copy2(source,destination)
            else:
                if source.stat().st_size>256_000:raise ValueError('large asset mismatch; automatic repair not registered')
                url=f'https://huggingface.co/{self.metadata["model"]}/resolve/{self.metadata["revision"]}/{row["file"]}'
                saved=ROOT/'temp/qwen17_asset_metadata/snapshot'/row['file']
                if saved.exists() and file_sha(saved)==row['sha256']:data=saved.read_bytes();url=str(saved.relative_to(ROOT))
                else:
                    with urllib.request.urlopen(url,timeout=40) as response:data=response.read(256_001)
                if len(data)>256_000 or digest(data)!=row['sha256']:raise ValueError('official pinned small asset mismatch')
                with destination.open('xb') as stream:stream.write(data)
                changes.append(dict(file=row['file'],original_sha256=file_sha(source),
                    pinned_sha256=row['sha256'],official_url=url,original_untouched=True))
            stat=destination.stat();verified.append(dict(file=row['file'],sha256=row['sha256'],bytes=stat.st_size,mtime_ns=stat.st_mtime_ns))
            print('Verified model asset',row['file'],flush=True)
        os.environ['UAV_MODEL_PATH']=str(target)
        write(self.out/'model_snapshot_preparation.json',dict(original_snapshot=str(original),changes=changes,
            valid_large_assets_hardlinked=True,original_assets_modified=False))
        write(self.out/'model_assets.json',dict(model=self.metadata['model'],revision=self.metadata['revision'],
            snapshot=str(target),files=verified,verification='streamed source SHA then same-inode hardlink, or checked exact pinned small bytes',
            original_assets_modified=False))

    def check(self):
        if time.perf_counter()-self.began>1800.:raise TimeoutError('repair wall budget exhausted')
        import resource
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>2*1024*1024:
            raise MemoryError('repair CPU RAM budget exhausted')

    def __call__(self,price,prepared,route,observations,notifications):
        self.check()
        offered=[n['id'] for n in prepared['nodes']]
        if not offered:return dict(schema_valid=True,node_ids=[],new_nodes=[],numeric=False),None
        sets=[offered]+[g['node_ids'] for g in prepared['groups'] if g['node_ids']]
        sets.extend([identifier] for identifier in offered)
        sets.extend([n['id'] for n in prepared['nodes'] if n['layer']==layer] for layer in (1,2))
        from itertools import product,islice
        required=[g['node_ids'] for g in prepared['groups'] if g['id'] in prepared['required_groups']]
        if required:sets.extend(list(ids) for ids in islice(product(*required),64))
        sets=[s for s in sets if s] or [[]]
        sets=list(dict.fromkeys(tuple(s) for s in sets))
        choices=[wire(dict(node_ids=list(s),new_xy=[])).decode() for s in sets]
        choices=[choice for choice in choices if parse_nodes(choice,price,prepared,route).get('schema_valid')]
        if not choices:raise ValueError('no validated public node combination')
        if len(choices)==1 and not offered:
            return dict(schema_valid=True,node_ids=[],new_nodes=[],numeric=False),None
        if self.calls>=20:raise RuntimeError('20 real LLM requests exhausted; no hidden numerical replacement')
        self.calls+=1;call_id=f'LLM{self.calls:03d}'
        public=dict(time_s=price.now,position_m=price.position,flown_m=price.flown,
            maximum_total_m=125,goal_m=[110,50],incumbent_route_m=route,
            observations=observations[-12:],controller_notifications=notifications,
            node_columns=['id','xy','layer','group','seed_cost'],
            feasible_nodes=[[n['id'],n['xy'],n['layer'],n['group_id'],round(n['seed_J'],3)] for n in prepared['nodes']],
            complete_corridors=prepared['groups'],allowed_actions={str(i):c for i,c in enumerate(choices)},
            uncertainty_rule='Only causal GP-derived costs, unknown is not low interference; no source locations or future readings')
        messages=model_messages(public)
        write(self.out/'LLM'/call_id/'request.json',dict(public=public,messages=messages,choices=choices,
            model=self.metadata['model'],device='cpu',input_context_max=8192,output_max=384))
        print('LLM request',call_id,'nodes',len(offered),'choices',len(choices),flush=True)
        try:
            result,_=self.policy.generate(messages,[str(i) for i in range(len(choices))],seed=2026120911+self.calls,temperature=.3,
                max_tokens=384,deadline=time.perf_counter()+120.)
        except BaseException as error:
            import traceback
            write(self.out/'LLM'/call_id/'error.json',dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
            raise
        expansion=choices[int(result['content'])]
        parsed=parse_nodes(expansion,price,prepared,route)
        write(self.out/'LLM'/call_id/'response.json',dict(result=result,expanded_node_proposal=expansion,parsed=parsed))
        self.rows.append(dict(call_id=call_id,**result,schema_valid=parsed.get('schema_valid')))
        if not parsed.get('schema_valid'):raise ValueError('actual LLM output failed validation; see saved raw response')
        parsed.update(numeric=False,call_id=call_id)
        print('LLM response',call_id,round(result['wall_seconds'],2),result['content'],flush=True)
        return parsed,dict(call_id=call_id,model=self.metadata['model'],device='cpu',
            raw=result['content'],prompt_tokens=result['prompt_tokens'],completion_tokens=result['completion_tokens'],
            wall_seconds=result['wall_seconds'],real_generate=True,proposal=parsed,action_count=len(choices))


def run(run_id):
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{2,63}',run_id):raise ValueError('fresh repair name required')
    out=ROOT/'outputs'/run_id;out.mkdir(exist_ok=False)
    original=ROOT/'outputs/onboard_probe_v1_20261209/private_scenario.json'
    contract=dict(schema='uav.onboard_response.development.v1',repair=True,utc=utc(),
        seed=2026120903,scenario_source=str(original.relative_to(ROOT)),scenario_sha256=digest(original.read_bytes()),
        same_scene_development=True,unseen_performance_claim=False,
        model_metadata=read(ROOT/'assets/model_provenance/Qwen3-1.7B.json'),
        arms=['paper_probe_retreat','paper_probe_llm'],
        user_authorization='2026-12-09: repair failure, finish start-to-goal replay, connect LLM when needed',
        resources=dict(total_wall_s=1800,per_arm_wall_s=750,model_requests=20,context_tokens=8192,
            output_tokens_per_call=384,CPU_threads=2,CPU_RAM_budget_MiB=2048,GPU_s=0,training=False,
            quantization='symmetric INT4 group128, data-free, FP32 compute',
            rrt_samples_per_event=384,branch_events_per_arm=20,evidence_bytes=350_000_000),
        unchanged=['GP','30m','1Hz/1dB actual point sensor','strict m>0 outage every <=.05s','125m/90s','linear power J'],
        changes=['advisory slows/replans rather than immediate long-retreat veto','critical actual/braking risk preempts',
            'retreat prefix verified until next real sample, then rechecked','real pinned Qwen1.7B CPU node proposals'],
        limitations=['known-scene debugging','no real compute-latency safety validation','no training','no LLM hypothesis GP yet'])
    hashes={}
    for p in [ROOT/'run.py',ROOT/'AGENTS.md',ROOT/'requirements.txt',ROOT/'docs/onboard_repair_trial.md',
            ROOT/'assets/model_provenance/Qwen3-1.7B.json',
            *sorted((ROOT/'src/uav_em').glob('*.py')),*sorted((ROOT/'tests').glob('*.py'))]:
        name=str(p.relative_to(ROOT));b=p.read_bytes();hashes[name]=digest(b)
        q=out/'frozen_source'/name;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(b)
    write(out/'registration.json',dict(contract=contract,implementation=hashes))
    spec=read(original);write(out/'private_scenario.json',spec)
    records=[];error=None;began=time.perf_counter();actor=None
    try:
        for arm in contract['arms']:
            if arm=='paper_probe_llm':
                import gc
                import ctypes
                gc.collect();ctypes.CDLL(None).malloc_trim(0)
                actor=NodeActor(out,began)
            record=execute(RadioWorld(spec),spec['seed'],arm,wall_s=750.,proposer=actor,max_events=20)
            records.append(record);write(out/'flights'/(arm+'.json'),record);export(record,out/(arm+'.gif'))
            write(out/(arm+'_verification.json'),verify(record,out/(arm+'.gif')))
            timeline(record,out/(arm+'_response.png'));field_comparison(record,out/(arm+'_field_scales.png'),arm)
            print('ARM CLOSED',arm,record['metrics'],record['failure'],flush=True)
            records[-1]=dict(arm=arm,metrics=record['metrics'],failure=record['failure'])
        write(out/'results.json',dict(arms={r['arm']:r['metrics'] for r in records},
            failures={r['arm']:r['failure'] for r in records},LLM=actor.rows if actor else [],
            total_wall_s=time.perf_counter()-began))
        import resource
        write(out/'resource_ledger.json',dict(total_wall_s=time.perf_counter()-began,
            peak_CPU_RAM_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            LLM_actual_requests=actor.calls if actor else 0,
            input_tokens=sum(r['prompt_tokens'] for r in actor.rows) if actor else 0,
            output_tokens=sum(r['completion_tokens'] for r in actor.rows) if actor else 0,
            LLM_generate_wall_s=sum(r['wall_seconds'] for r in actor.rows) if actor else 0,
            GPU_s=0,training=False))
        if time.perf_counter()-began>1800.:raise TimeoutError('total repair wall budget')
        if sum(p.stat().st_size for p in out.rglob('*') if p.is_file())>350_000_000:raise RuntimeError('repair evidence budget')
        for name,sha in hashes.items():assert digest((ROOT/name).read_bytes())==sha
    except BaseException as exc:error=dict(type=type(exc).__name__,message=str(exc));raise
    finally:write(out/'closed.json',dict(utc=utc(),error=error,recorded=len(records)))
    return out


def check_model(run_id):
    """One public saved request, no flight/world access; independently logged."""
    import traceback
    out=ROOT/'outputs'/run_id;out.mkdir(exist_ok=False);began=time.perf_counter()
    packet=ROOT/'outputs/onboard_repair_v3_20261209/LLM/LLM001/request.json'
    write(out/'registration.json',dict(contract=dict(schema='uav.onboard_model_smoke.v1',
        packet=str(packet.relative_to(ROOT)),packet_sha256=digest(packet.read_bytes()),model_requests=1,
        total_wall_s=300,request_wall_s=120,GPU_s=0,training=False,
        purpose='diagnose actual CPU model integration using already public causal packet; no flight')))
    actor=NodeActor(out,began);request=read(packet);error=None
    try:
        result,_=actor.policy.generate(model_messages(request['public']),[str(i) for i in range(len(request['choices']))],
            seed=2026120912,temperature=.3,max_tokens=384,deadline=time.perf_counter()+120.)
        write(out/'result.json',result);print(result,flush=True)
    except BaseException as exc:
        error=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
        write(out/'error.json',error);raise
    finally:write(out/'closed.json',dict(error=error,wall_s=time.perf_counter()-began))
    return out
