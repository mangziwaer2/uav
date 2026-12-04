"""Local Qwen inference and direct LoRA policy gradients; no SFT stage."""
from contextlib import nullcontext
import hashlib
import math
import os
from pathlib import Path
import time
import numpy as np
from .action_interface import TokenTrie
from .io import read,write,wire,digest,utc


def resolve_model_path(metadata):
    """Relocatable snapshot; asset hashes remain pinned to the official revision."""
    explicit=os.environ.get('UAV_MODEL_PATH')
    candidates=[explicit] if explicit else [metadata.get('cache','')]
    for name in candidates:
        if name and Path(name).expanduser().is_dir():return Path(name).expanduser().resolve()
    if explicit:raise FileNotFoundError('UAV_MODEL_PATH must point to the directory containing config.json and model shards')
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(metadata['model'],revision=metadata['revision'],local_files_only=True)).resolve()
    except (OSError,ValueError):
        raise FileNotFoundError('Set UAV_MODEL_PATH to an official Qwen3-4B snapshot; see docs/RUNNING.md') from None


def group_advantages(rewards,arrivals):
    values=np.asarray(rewards,float)
    if not np.isfinite(values).all():raise ValueError('finite actual episode rewards required')
    if not any(arrivals):return np.zeros(len(values)),'all_failed'
    scale=float(values.std())
    if scale<1e-7:return np.zeros(len(values)),'equal_returns'
    return (values-values.mean())/(scale+1e-4),None


def clipped_objective(new_logp,old_logp,advantage,epsilon=.2):
    import torch
    ratio=torch.exp(new_logp-old_logp)
    return -torch.minimum(ratio*advantage,torch.clamp(ratio,1.-epsilon,1.+epsilon)*advantage)


def verify_assets(metadata,output,check):
    result=[];snapshot=resolve_model_path(metadata)
    for row in metadata['files']:
        check();path=snapshot/row['file'];checksum=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(16*1024*1024),b''):
                check();checksum.update(block)
        if checksum.hexdigest()!=row['sha256']:raise ValueError('model asset SHA mismatch: '+row['file'])
        result.append(dict(file=row['file'],sha256=checksum.hexdigest(),bytes=path.stat().st_size,
                           mtime_ns=path.stat().st_mtime_ns))
        print('Verified model asset',row['file'],flush=True)
    write(output,dict(model=metadata['model'],revision=metadata['revision'],snapshot=str(snapshot),files=result,
                      original_assets_modified=False,utc=utc()))


class LocalPolicy:
    def __init__(self,metadata,resources,check,training=False):
        self.metadata=metadata;self.resources=resources;self.check=check;self.step=0
        self.context=16384;self.records=[];self.training_enabled=training
        cache=resolve_model_path(metadata)
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        self.torch=torch;torch.set_num_threads(2);torch.manual_seed(2026120317)
        total=torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction((resources['owned_memory_MiB']-1024)*1024**2/total)
        # Run.execute verifies every pinned asset SHA before this local load.
        self.tokenizer=AutoTokenizer.from_pretrained(str(cache),local_files_only=True,trust_remote_code=False)
        model=AutoModelForCausalLM.from_pretrained(str(cache),local_files_only=True,
            torch_dtype=torch.bfloat16,trust_remote_code=False,attn_implementation='sdpa').to('cuda').eval()
        if getattr(model.config,'_commit_hash',None) not in (None,metadata['revision']) or model.config.model_type!='qwen3':
            raise ValueError('loaded base identity mismatch')
        self.base_parameters=sum(p.numel() for p in model.parameters())
        if training:
            from peft import LoraConfig,get_peft_model
            model=get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',r=16,lora_alpha=32,
                lora_dropout=0.,target_modules=['q_proj','v_proj'],bias='none'))
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            self.optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=5e-5,weight_decay=0.)
        self.model=model
        self.trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad) if training else 0

    def generate(self,messages,choices,*,seed,temperature,max_tokens,deadline,collect=False):
        self.check();torch=self.torch
        self.model_generate_invoked=False;self.last_ids=None;self.last_prompt_size=0
        from transformers import LogitsProcessor
        text=self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=self.tokenizer([text],return_tensors='pt').to('cuda');prompt=inputs.input_ids[0].tolist();size=len(prompt)
        self.last_prompt_size=size
        sequences=[self.tokenizer.encode(raw,add_special_tokens=False) for raw in choices] if choices else None
        trie=TokenTrie(sequences,self.tokenizer.eos_token_id) if sequences else None
        count=min(max_tokens,max(map(len,sequences))+1) if sequences else max_tokens
        if sequences and max(map(len,sequences))+1>max_tokens:raise ValueError('a complete action exceeds registered output')
        if size+count>self.context:raise ValueError('registered context exceeded')
        owner=self
        class Deadline(LogitsProcessor):
            def __call__(self,input_ids,scores):
                owner.last_ids=input_ids.detach()
                owner.check()
                if time.perf_counter()>deadline:raise RuntimeError('model request wall exhausted')
                return scores
        kwargs={}
        if trie:kwargs['prefix_allowed_tokens_fn']=lambda batch,ids:trie.allowed(ids[size:].tolist())
        self.model.eval();torch.manual_seed(int(seed)%2**32);started=time.perf_counter()
        self.model_generate_invoked=True
        with torch.inference_mode():
            output=self.model.generate(**inputs,max_new_tokens=count,do_sample=True,temperature=temperature,
                top_p=1.,top_k=0,pad_token_id=self.tokenizer.eos_token_id,eos_token_id=self.tokenizer.eos_token_id,
                logits_processor=[Deadline()],return_dict_in_generate=True,output_scores=bool(collect),
                use_cache=True,**kwargs)
        suffix=output.sequences[0,size:].tolist();content=self.tokenizer.decode(suffix,skip_special_tokens=True)
        if choices and content not in choices:raise ValueError('actual model output is outside published JSON actions')
        record=None
        if collect:
            if not trie:raise ValueError('direct RL expects its registered finite action domain')
            allowed=[trie.allowed(suffix[:i]) for i in range(len(suffix))]
            old=float(sum(torch.log_softmax(score[0].float(),dim=-1)[token].item() for score,token in zip(output.scores,suffix)))
            record=dict(prompt=prompt,completion=suffix,allowed=allowed,old_logp=old,temperature=temperature,
                        policy_step=self.step,stochastic_positions=sum(len(a)>1 for a in allowed))
        elapsed=time.perf_counter()-started
        result=dict(content=content,prompt_tokens=size,completion_tokens=len(suffix),wall_seconds=elapsed,
            model=self.metadata['model'],base_revision=self.metadata['revision'],policy_step=self.step,
            grammar_constrained=bool(trie),selected_action_index=choices.index(content) if choices else None)
        del output,inputs
        torch.cuda.empty_cache()
        return result,record

    def gradient_preflight(self,messages,choices):
        """Full-model backward/memory check; clear gradients, never step."""
        if not self.training_enabled:raise RuntimeError('gradient preflight needs the training policy')
        torch=self.torch;started=time.perf_counter();self.check()
        def adapter_digest():
            checksum=hashlib.sha256()
            for name,p in self.model.named_parameters():
                if p.requires_grad:
                    checksum.update(name.encode());checksum.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            return checksum.hexdigest()
        before=adapter_digest()
        text=self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        prompt=self.tokenizer.encode(text,add_special_tokens=False)
        sequences=[self.tokenizer.encode(raw,add_special_tokens=False) for raw in choices]
        trie=TokenTrie(sequences,self.tokenizer.eos_token_id)
        suffix=sequences[0]+[self.tokenizer.eos_token_id]
        if len(prompt)+len(suffix)>self.context:raise ValueError('gradient preflight exceeds registered context')
        ids=torch.tensor([prompt+suffix],device='cuda',dtype=torch.long)
        torch.cuda.reset_peak_memory_stats();self.model.train();self.optimizer.zero_grad(set_to_none=True)
        logits=self.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,logits_to_keep=len(suffix)+1).logits[0,:-1]
        terms=[]
        for i,token in enumerate(suffix):
            allowed=trie.allowed(suffix[:i])
            if len(allowed)>1:terms.append(-torch.log_softmax(logits[i,allowed].float(),dim=-1)[allowed.index(token)])
        if not terms:raise ValueError('gradient preflight requires a real choice')
        loss=torch.stack(terms).sum();loss.backward()
        norm=float(torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad],1.))
        if not math.isfinite(norm) or norm<=0:raise RuntimeError('gradient preflight has no finite nonzero gradient')
        peak=torch.cuda.max_memory_allocated()/1024**2
        self.optimizer.zero_grad(set_to_none=True);self.model.eval()
        del logits,loss,terms,ids
        torch.cuda.empty_cache();after=adapter_digest()
        if before!=after or self.step:raise RuntimeError('gradient preflight changed adapter weights')
        self.check()
        return dict(prompt_tokens=len(prompt),completion_tokens=len(suffix),gradient_norm=norm,peak_allocated_MiB=peak,
                    adapter_sha256_before=before,adapter_sha256_after=after,optimizer_steps=0,
                    synthetic_check_only=True,no_task_return_used=True,wall_seconds=time.perf_counter()-started)

    def update(self,episodes,beta=.01):
        if not self.training_enabled:raise RuntimeError('training is not enabled')
        torch=self.torch;rewards=[e['reward'] for e in episodes]
        advantages,skip=group_advantages(rewards,[e['arrived'] for e in episodes])
        if skip:return dict(updated=False,reason=skip,rewards=rewards,advantages=advantages.tolist(),step=self.step)
        self.model.train();self.optimizer.zero_grad(set_to_none=True);losses=[];kls=[];ratios=[];used=0
        for episode,advantage in zip(episodes,advantages):
            for record in episode['policy_records']:
                self.check()
                if record['policy_step']!=self.step:raise ValueError('stale on-policy trajectory')
                if not record['stochastic_positions']:continue
                ids=torch.tensor([record['prompt']+record['completion']],device='cuda',dtype=torch.long)
                count=len(record['completion']);mask=torch.ones_like(ids)
                logits=self.model(input_ids=ids,attention_mask=mask,use_cache=False,logits_to_keep=count+1).logits[0,:-1]
                with torch.no_grad(),self.model.disable_adapter():
                    ref=self.model(input_ids=ids,attention_mask=mask,use_cache=False,logits_to_keep=count+1).logits[0,:-1]
                selected=[];kl=[]
                for i,(token,allowed) in enumerate(zip(record['completion'],record['allowed'])):
                    if len(allowed)==1:continue
                    index=allowed.index(token)
                    a=torch.log_softmax(logits[i,allowed].float()/record['temperature'],dim=-1)
                    b=torch.log_softmax(ref[i,allowed].float()/record['temperature'],dim=-1)
                    selected.append(a[index]);kl.append((a.exp()*(a-b)).sum())
                logp=torch.stack(selected).sum();divergence=torch.stack(kl).sum()
                objective=clipped_objective(logp,record['old_logp'],float(advantage))
                loss=(objective+beta*divergence)/len(episodes)
                if not torch.isfinite(loss):raise RuntimeError('nonfinite policy loss')
                loss.backward();used+=1
                losses.append(float(loss.detach()));kls.append(float(divergence.detach()))
                ratios.append(float(torch.exp(logp.detach()-record['old_logp'])))
                del logits,ref,ids,mask,logp,divergence,loss,objective
                torch.cuda.empty_cache()
        norm=float(torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad],1.))
        if not math.isfinite(norm):raise RuntimeError('nonfinite policy gradient')
        if used:self.optimizer.step();self.step+=1
        self.optimizer.zero_grad(set_to_none=True);self.model.eval();torch.cuda.empty_cache()
        return dict(updated=bool(used),step=self.step,rewards=rewards,advantages=advantages.tolist(),
            action_records=used,loss_sum=sum(losses),mean_KL=float(np.mean(kls)) if kls else 0.,
            mean_ratio=float(np.mean(ratios)) if ratios else 1.,gradient_norm=norm)

    def save(self,folder):
        if not self.training_enabled:return
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        self.model.save_pretrained(folder,safe_serialization=True)
        # One durable continuation state; final adapter and trace remain reviewable.
        self.torch.save(dict(step=self.step,optimizer=self.optimizer.state_dict(),torch_rng=self.torch.get_rng_state(),
                             cuda_rng=self.torch.cuda.get_rng_state_all()),folder/'optimizer_state.pt')
        (folder/'training_state.json').write_bytes(wire(dict(step=self.step,base_model=self.metadata['model'],
            revision=self.metadata['revision'],trainable_parameters=self.trainable_parameters,SFT_performed=False)))

    def reload_delivery(self,folder):
        """Post-training evaluation uses the serialized adapter, checked exactly."""
        from peft import get_peft_model_state_dict
        previous={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(self.model).items()}
        self.model.load_adapter(str(folder),adapter_name='delivered',is_trainable=False)
        self.model.set_adapter('delivered');self.model.eval()
        restored=get_peft_model_state_dict(self.model,adapter_name='delivered')
        if set(previous)!=set(restored) or any(not self.torch.equal(previous[k],restored[k].detach().cpu()) for k in previous):
            raise RuntimeError('serialized adapter reload differs from trained weights')
        return dict(exact_adapter_reload=True,tensors=len(previous),policy_step=self.step,
                    adapter_file_sha256=hashlib.sha256((Path(folder)/'adapter_model.safetensors').read_bytes()).hexdigest(),
                    post_training_evaluation_uses_reloaded_adapter=True)
