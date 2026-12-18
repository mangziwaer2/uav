"""Name-checked CPU streaming of immutable safetensors, without shared pointer aliases."""
from pathlib import Path
from .io import read


def install(model,folder,dtype):
    import torch
    from safetensors import safe_open
    folder=Path(folder);index=read(folder/'model.safetensors.index.json')['weight_map']
    shapes={};native_dtypes={}
    for name in sorted(set(index.values())):
        with safe_open(folder/name,framework='pt',device='cpu') as stream:
            for key in stream.keys():
                shapes[key]=tuple(stream.get_slice(key).get_shape());native_dtypes[key]=stream.get_tensor(key).dtype
    tensors=0;handles=[]
    def make_hooks(entries):
        def load(module,args):
            for local,key,shape,parameter_dtype in entries:
                with safe_open(folder/index[key],framework='pt',device='cpu') as stream:
                    value=stream.get_tensor(key)
                if tuple(value.shape)!=shape:raise ValueError('streamed parameter shape mismatch: '+key)
                module._parameters[local]=torch.nn.Parameter(value.to(dtype=parameter_dtype),requires_grad=False)
        def unload(module,args,output):
            for local,key,shape,parameter_dtype in entries:
                module._parameters[local]=torch.nn.Parameter(torch.empty(shape,device='meta',dtype=parameter_dtype),requires_grad=False)
        return load,unload
    for prefix,module in model.named_modules():
        entries=[]
        for local,value in module.named_parameters(recurse=False):
            key=f'{prefix}.{local}' if prefix else local
            if key not in index and key=='lm_head.weight' and model.config.tie_word_embeddings:key='model.embed_tokens.weight'
            if key not in index or shapes[key]!=tuple(value.shape):raise ValueError('checkpoint/model parameter mismatch: '+key)
            large_table=isinstance(module,torch.nn.Embedding) or (value.ndim==2 and value.shape[0]>65536)
            parameter_dtype=native_dtypes[key] if large_table else dtype
            entries.append((local,key,tuple(value.shape),parameter_dtype));tensors+=1
        if entries:
            load,unload=make_hooks(entries)
            handles.extend([module.register_forward_pre_hook(load),module.register_forward_hook(unload)])
            for local,key,shape,parameter_dtype in entries:
                module._parameters[local]=torch.nn.Parameter(torch.empty(shape,device='meta',dtype=parameter_dtype),requires_grad=False)
            if isinstance(module,torch.nn.Embedding):
                handles.append(module.register_forward_hook(lambda module,args,output:output.to(dtype=dtype)))
    model._cpu_stream_handles=handles
    return dict(mode='named immutable safetensors per leaf module',parameter_tensors=tensors,
        all_shapes_checked=True,weight_files=sorted(set(index.values())),weights_modified=False,
        large_tables_kept_in_native_storage_dtype=True,compute_dtype=str(dtype))
