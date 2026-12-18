"""Pinned local Qwen inference and optional delivered adapters."""
import hashlib
import os
from pathlib import Path
import time
from .action_interface import TokenTrie
from .io import read,write,digest,utc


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
        raise FileNotFoundError('Set UAV_MODEL_PATH to the registered official '+metadata['model']+' snapshot; see docs/RUNNING.md') from None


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
    def __init__(self,metadata,resources,check,training=False,context=16384,dtype='bfloat16',device='cuda',threads=2,offload_folder=None,quant_folder=None):
        self.metadata=metadata;self.resources=resources;self.check=check;self.step=0
        if training:raise ValueError('training is archived; this runtime performs inference only')
        if device not in ('cuda','cpu'):raise ValueError('explicit cpu/cuda device required')
        self.context=context;self.device=device;self.cpu_disk_offload=bool(device=='cpu' and offload_folder);self._request_deadline=None
        cache=resolve_model_path(metadata)
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        self.torch=torch;torch.set_num_threads(threads);torch.manual_seed(2026120317)
        if dtype=='auto':dtype='bfloat16' if torch.cuda.is_bf16_supported() else 'float16'
        if dtype not in ('bfloat16','float16') and not (dtype=='float32' and device=='cpu'):
            raise ValueError('explicit supported inference dtype required')
        self.runtime_dtype=dtype
        if device=='cuda':
            total=torch.cuda.get_device_properties(0).total_memory
            headroom=512 if metadata['model']=='Qwen/Qwen3-1.7B' else 1024
            torch.cuda.set_per_process_memory_fraction((resources['owned_memory_MiB']-headroom)*1024**2/total)
        # The flight runner verifies every pinned asset SHA before this load.
        self.tokenizer=AutoTokenizer.from_pretrained(str(cache),local_files_only=True,trust_remote_code=False)
        if self.cpu_disk_offload:
            torch.backends.mkldnn.enabled=False
            from transformers import AutoConfig,GenerationConfig
            from accelerate import init_empty_weights
            config=AutoConfig.from_pretrained(str(cache),local_files_only=True,trust_remote_code=False)
            with init_empty_weights():
                model=AutoModelForCausalLM.from_config(config,torch_dtype=getattr(torch,dtype),attn_implementation='sdpa')
            if quant_folder:
                from .cpu_quant import install
                def stream_check():
                    check()
                    if self._request_deadline is not None and time.perf_counter()>self._request_deadline:
                        raise RuntimeError('model request wall exhausted during weight streaming')
                self.stream_audit=install(model,quant_folder,stream_check)
            else:
                from .cpu_stream import install
                self.stream_audit=install(model,cache,getattr(torch,dtype))
            model.generation_config=GenerationConfig.from_pretrained(str(cache),local_files_only=True)
        else:
            model=AutoModelForCausalLM.from_pretrained(str(cache),local_files_only=True,
                torch_dtype=getattr(torch,dtype),trust_remote_code=False,attn_implementation='sdpa').to(device)
        model=model.eval()
        if self.cpu_disk_offload and not quant_folder:
            # Keep the large vocabulary projection within the container's
            # memory bound, without changing any model weights.
            head=model.get_output_embeddings()
            def project(hidden):
                return torch.cat([torch.nn.functional.linear(hidden,head.weight[i:i+8192].to(dtype=hidden.dtype))
                    for i in range(0,head.out_features,8192)],dim=-1)
            if hasattr(head,'_old_forward'):head._old_forward=project
            else:head.forward=project
        if getattr(model.config,'_commit_hash',None) not in (None,metadata['revision']) or model.config.model_type!='qwen3':
            raise ValueError('loaded base identity mismatch')
        self.base_parameters=sum(p.numel() for p in model.parameters())
        self.model=model

    def load_inference_adapter(self,folder):
        from peft import PeftModel
        state=read(Path(folder)/'training_state.json')
        if (state['base_model'],state['revision'])!=(self.metadata['model'],self.metadata['revision']):
            raise ValueError('adapter/base identity mismatch')
        self.model=PeftModel.from_pretrained(self.model,str(folder),is_trainable=False).eval();self.step=state['step']
        return dict(policy_step=self.step,adapter_sha256=digest((Path(folder)/'adapter_model.safetensors').read_bytes()))

    def generate(self,messages,choices,*,seed,temperature,max_tokens,deadline,collect=False):
        if collect:raise ValueError('training collection is archived')
        self.check();torch=self.torch
        self._request_deadline=deadline
        self.model_generate_invoked=False;self.last_ids=None;self.last_prompt_size=0
        from transformers import LogitsProcessor
        text=self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=self.tokenizer([text],return_tensors='pt').to(self.device);prompt=inputs.input_ids[0].tolist();size=len(prompt)
        self.last_prompt_size=size
        factorized=isinstance(choices,dict) and choices.get('kind')=='factorized_coordinates_v1'
        sequences=[self.tokenizer.encode(raw,add_special_tokens=False) for raw in choices] if choices and not factorized else None
        trie=TokenTrie(sequences,self.tokenizer.eos_token_id) if sequences else None
        if factorized:
            from .coordinate_policy import ProductGrammar
            trie=ProductGrammar(self.tokenizer,choices)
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
        if self.cpu_disk_offload:kwargs['logits_to_keep']=1
        if trie:kwargs['prefix_allowed_tokens_fn']=lambda batch,ids:trie.allowed(ids[size:].tolist())
        self.model.eval();torch.manual_seed(int(seed)%2**32);started=time.perf_counter()
        self.model_generate_invoked=True
        with torch.inference_mode():
            output=self.model.generate(**inputs,max_new_tokens=count,do_sample=True,temperature=temperature,
                top_p=1.,top_k=0,pad_token_id=self.tokenizer.eos_token_id,eos_token_id=self.tokenizer.eos_token_id,
                logits_processor=[Deadline()],return_dict_in_generate=True,output_scores=False,
                use_cache=True,**kwargs)
        suffix=output.sequences[0,size:].tolist();content=self.tokenizer.decode(suffix,skip_special_tokens=True)
        if choices and not factorized and content not in choices:raise ValueError('actual model output is outside published JSON actions')
        record=None
        elapsed=time.perf_counter()-started
        result=dict(content=content,prompt_tokens=size,completion_tokens=len(suffix),wall_seconds=elapsed,
            model=self.metadata['model'],base_revision=self.metadata['revision'],policy_step=self.step,
            dtype=self.runtime_dtype,
            quantization=getattr(self,'stream_audit',{}).get('quantization'),
            grammar_constrained=bool(trie),coordinate_generated=factorized,
            selected_action_index=choices.index(content) if choices and not factorized else None)
        del output,inputs
        if self.device=='cuda':torch.cuda.empty_cache()
        return result,record

