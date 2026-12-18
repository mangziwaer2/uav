"""Single-flight model profiles, resource accounting and inference actor."""
from pathlib import Path
import json
import time
from . import experiment as flight
from .action_interface import prepare as prepare_actions
from .io import digest,read,write,utc,locked_file
from .planner import ActorInfrastructureError

MODEL='Qwen/Qwen3-4B'
REVISION='1cfa9a7208912126459214e8b04321603b3df60c'
MODELS={MODEL:dict(id=MODEL,revision=REVISION,provenance='assets/model_provenance/Qwen3-4B.json'),
        'Qwen/Qwen3-1.7B':dict(id='Qwen/Qwen3-1.7B',revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e',provenance='assets/model_provenance/Qwen3-1.7B.json')}

PUBLIC_INPUTS=['current noisy total-interference point readings','UAV position/time/flown distance/energy',
    'known 2.5D buildings and goal','causal supported GP and explicit unknown labels',
    'mutually exclusive compressed conditional worlds','public operator evaluations and complete-route catalog']


def template(run_id=None,mode=None,seed_base=None):
    return dict(model=MODELS[MODEL],context=16384,initial_output=4096,other_output=1536,
        research=dict(coordinates=True),resources=dict(wall_s=3600.,gpu_wall_s=3000.,
        flight_s=2700.,event_s=900.,request_s=240.,sensor_draws=50000,truth_receivers=12000000,
        source_evaluations=1500000,source_GP_points=4000000,source_diagnostic_receivers=300000,
        evidence_bytes=2*1024**3,owned_memory_MiB=19456))

class Budget:
    def __init__(self,out,config):
        self.out=Path(out);self.config=config;self.limits=config['resources'];self.started=read(self.out/'started.json')['unix']
        self.last_disk=0.;self.external_stop=False

    def check(self):
        now=time.time()
        if self.external_stop or now-self.started>self.limits['wall_s']:raise ActorInfrastructureError('flight wall/stop condition')
        if now-self.last_disk>10.:
            self.last_disk=now
            if (self.out/'fault_stop.json').exists():raise ActorInfrastructureError('owned supervisor stopped this run')
            if sum(p.stat().st_size for p in self.out.rglob('*') if p.is_file())>self.limits['evidence_bytes']:raise ActorInfrastructureError('evidence storage resource exhausted')

    def spend(self,**amounts):
        self.check()
        with locked_file(self.out/'resource_ledger.json') as stream:
            stream.seek(0);text=stream.read();values=json.loads(text) if text else {}
            for key,value in amounts.items():
                if value<0 or (key in self.limits and values.get(key,0)+value>self.limits[key]):raise ActorInfrastructureError('resource exhausted: '+key)
            for key,value in amounts.items():values[key]=values.get(key,0)+value
            stream.seek(0);stream.truncate();json.dump(values,stream);stream.flush()


class Actor:
    def __init__(self,policy,budget,key,deadline):
        self.policy=policy;self.budget=budget;self.key=key;self.variant='structured';self.offset=0;self.deadline=deadline
        self.attempt=0;self.choices=None

    def prepare(self,phase,messages):
        messages=flight.add_link_facts(messages)
        if self.budget.config.get('research'):
            from .packet import compact,brief_worlds
            messages=brief_worlds(compact(messages))
        if phase=='nodes' and self.budget.config.get('research',{}).get('coordinates'):
            from .coordinate_policy import prepare
            messages,self.choices=prepare(messages,int(digest((self.key,phase,self.offset))[:8],16))
            return messages
        messages,self.choices=prepare_actions(phase,messages,int(digest((self.key,phase,self.offset))[:8],16))
        return messages

    def __call__(self,phase,messages):
        self.attempt+=1;self.budget.check()
        name=f'{self.variant}_{self.key}_{phase}_a{self.attempt:04d}_s{self.offset:03d}'
        seed=int(digest((self.key,phase,self.attempt,self.offset))[:8],16)
        request=dict(model=self.budget.config['model']['id'],base_revision=self.budget.config['model']['revision'],policy_step=self.policy.step,messages=messages,seed=seed,
            max_tokens=self.budget.config['initial_output'] if phase=='initial' else self.budget.config['other_output'],mode=self.variant,phase=phase)
        if isinstance(self.choices,dict):request['action_domain']=self.choices
        write(self.budget.out/'requests'/(name+'.json'),request)
        receipt=dict(utc=utc(),request_sha256=digest(request));began=time.perf_counter()
        self.budget.spend(request_attempts=1)
        try:
            result,_=self.policy.generate(messages,self.choices,seed=seed,temperature=.7,
                max_tokens=request['max_tokens'],deadline=min(self.deadline,time.perf_counter()+self.budget.limits['request_s']),collect=False)
            receipt.update(result)
            self.budget.spend(completed_model_requests=1,prompt_tokens=result['prompt_tokens'],completion_tokens=result['completion_tokens'])
        except BaseException as exc:
            receipt.update(error=type(exc).__name__+': '+str(exc),model_generate_invoked=self.policy.model_generate_invoked,wall_seconds=time.perf_counter()-began)
            if self.policy.last_ids is not None:
                partial=self.policy.last_ids[0,self.policy.last_prompt_size:].tolist()
                receipt.update(partial_content=self.policy.tokenizer.decode(partial,skip_special_tokens=True),partial_completion_tokens_lower_bound=len(partial))
            write(self.budget.out/'receipts'/(name+'.json'),receipt)
            raise ActorInfrastructureError('model inference stopped; no numerical fallback: '+str(exc)) from exc
        receipt['wall_seconds']=time.perf_counter()-began;write(self.budget.out/'receipts'/(name+'.json'),receipt)
        return result['content']


