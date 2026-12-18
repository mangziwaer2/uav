"""Data-free groupwise INT4 storage and bounded CPU dequantization for inference."""
from pathlib import Path
import hashlib
import numpy as np
from .io import read,write,digest


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def prepare(source,target,check=lambda:None):
    import torch
    from safetensors import safe_open
    torch.set_num_threads(2)
    source,target=Path(source),Path(target)
    origin=read(source/'model.safetensors.index.json')['weight_map']
    target.mkdir(exist_ok=False);entries={}
    write(target/'registration.json',dict(kind='data-free symmetric INT4 group128',training=False,
        source_index_sha256=file_sha(source/'model.safetensors.index.json'),source=str(source),
        group_size=128,calibration_data=None))
    for shard in sorted(set(origin.values())):
        with safe_open(source/shard,framework='pt',device='cpu') as stream:
            for key in sorted(k for k in origin if origin[k]==shard):
                check();shape=tuple(stream.get_slice(key).get_shape());stem=f'W{len(entries):04d}'
                if len(shape)!=2:
                    a=stream.get_tensor(key).float().numpy();np.save(target/(stem+'.npy'),a)
                    entries[key]=dict(shape=shape,kind='float32',file=stem+'.npy',sha256=file_sha(target/(stem+'.npy')))
                    continue
                rows,columns=shape;group=min(128,columns)
                if columns%group or columns%2:raise ValueError('unsupported INT4 grouping')
                qfile=stem+'.q4';sfile=stem+'.scale'
                q=np.memmap(target/qfile,mode='w+',dtype='uint8',shape=(rows,columns//2))
                scales=np.memmap(target/sfile,mode='w+',dtype='float16',shape=(rows,columns//group))
                squared_error=squared_weight=0.
                for start in range(0,rows,128):
                    check();end=min(rows,start+128)
                    w=stream.get_slice(key)[start:end,:].float().reshape(end-start,columns//group,group)
                    s=(w.abs().amax(-1)/7.).clamp_min(6e-8).half().float()
                    z=(w/s[...,None]).round().clamp(-7,7)
                    squared_error+=float(((z*s[...,None]-w)**2).sum());squared_weight+=float((w*w).sum())
                    values=(z.reshape(end-start,columns)+8).to(torch.uint8)
                    q[start:end]=(values[:,0::2] | (values[:,1::2]<<4)).numpy()
                    scales[start:end]=s.numpy()
                q.flush();scales.flush();del q,scales
                entries[key]=dict(shape=shape,kind='int4',qfile=qfile,scale_file=sfile,group=group,
                    relative_RMSE=float(np.sqrt(squared_error/max(squared_weight,1e-30))),
                    q_sha256=file_sha(target/qfile),scale_sha256=file_sha(target/sfile))
                print('INT4 prepared',key,shape,flush=True)
    manifest=dict(entries=entries,training=False,parameters_changed_by_quantization=True,
        bytes=sum(p.stat().st_size for p in target.iterdir() if p.is_file()))
    write(target/'manifest.json',manifest);return manifest


def matrix(folder,entry,rows=None):
    import torch
    count,columns=entry['shape'];group=entry['group']
    q=np.memmap(Path(folder)/entry['qfile'],mode='c',dtype='uint8',shape=(count,columns//2))
    s=np.memmap(Path(folder)/entry['scale_file'],mode='c',dtype='float16',shape=(count,columns//group))
    if rows is not None:q=q[rows];s=s[rows]
    packed=torch.from_numpy(np.asarray(q));scale=torch.from_numpy(np.asarray(s)).float()
    shape=(*packed.shape[:-1],columns)
    unpacked=torch.empty(shape,dtype=torch.uint8)
    unpacked[...,0::2]=packed&15;unpacked[...,1::2]=packed>>4
    value=unpacked.float().sub_(8.)
    value.reshape(*shape[:-1],columns//group,group).mul_(scale[...,None])
    return value


def install(model,folder,check=lambda:None):
    import torch
    folder=Path(folder);manifest=read(folder/'manifest.json');entries=manifest['entries']
    handles=[]
    def hooks(metadata):
        def load(module,args):
            check()
            for local,entry in metadata:
                value=matrix(folder,entry) if entry['kind']=='int4' else torch.from_numpy(np.load(folder/entry['file'])).float()
                module._parameters[local]=torch.nn.Parameter(value,requires_grad=False)
        def unload(module,args,output):
            for local,entry in metadata:
                module._parameters[local]=torch.nn.Parameter(torch.empty(entry['shape'],device='meta'),requires_grad=False)
            import ctypes
            ctypes.CDLL(None).malloc_trim(0)
        return load,unload
    for prefix,module in model.named_modules():
        metadata=[]
        for local,param in module.named_parameters(recurse=False):
            key=f'{prefix}.{local}' if prefix else local
            if key not in entries and key=='lm_head.weight' and model.config.tie_word_embeddings:key='model.embed_tokens.weight'
            if key not in entries or tuple(entries[key]['shape'])!=tuple(param.shape):raise ValueError('INT4 shape mismatch: '+key)
            metadata.append((local,entries[key]))
        if not metadata:continue
        if isinstance(module,torch.nn.Embedding):
            entry=metadata[0][1]
            def embedding(ids,entry=entry):
                check();flat=ids.detach().cpu().numpy().reshape(-1)
                return matrix(folder,entry,flat).reshape(*ids.shape,entry['shape'][1])
            module.forward=embedding
        elif prefix=='lm_head':
            entry=metadata[0][1]
            def head(hidden,entry=entry):
                parts=[]
                for start in range(0,entry['shape'][0],4096):
                    check();weight=matrix(folder,entry,slice(start,start+4096))
                    parts.append(torch.nn.functional.linear(hidden,weight))
                return torch.cat(parts,dim=-1)
            module.forward=head
        else:
            load,unload=hooks(metadata);handles.extend([module.register_forward_pre_hook(load),module.register_forward_hook(unload)])
        for local,entry in metadata:
            module._parameters[local]=torch.nn.Parameter(torch.empty(entry['shape'],device='meta'),requires_grad=False)
    model._int4_handles=handles
    return dict(quantization='data-free symmetric INT4 group128',training=False,
        artifact_directory=str(folder),compressed_bytes=manifest['bytes'],
        matrix_relative_RMSE={k:v['relative_RMSE'] for k,v in entries.items() if v['kind']=='int4'},
        manifest_sha256=digest((folder/'manifest.json').read_bytes()),all_shapes_checked=True)
