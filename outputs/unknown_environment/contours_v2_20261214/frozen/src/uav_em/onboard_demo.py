"""A frozen uniform-low-interference component fixture, not a performance trial."""
import re
import numpy as np
from .io import ROOT,write,read,digest,utc
from .onboard_run import execute
from .onboard_replay import export
from .onboard_audit import verify


class UniformLowFixture:
    def truth(self,xy,t):
        a=np.asarray(xy)
        return -100. if a.ndim==1 else np.full(a.shape[:-1],-100.)
    def source_positions_for_evaluation(self,t):return []


def run(run_id):
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{2,63}',run_id):raise ValueError('fresh simple component demo name required')
    seed=2026120905
    for p in (ROOT/'outputs').glob('*/registration.json'):
        if read(p).get('contract',{}).get('seed')==seed:raise ValueError('component seed already closed')
    out=ROOT/'outputs'/run_id;out.mkdir(exist_ok=False);hashes={}
    for p in [ROOT/'run.py',ROOT/'AGENTS.md',ROOT/'requirements.txt',ROOT/'docs/onboard_probe_component_demo.md',
            *sorted((ROOT/'src/uav_em').glob('*.py')),*sorted((ROOT/'tests').glob('*.py'))]:
        name=str(p.relative_to(ROOT));b=p.read_bytes();hashes[name]=digest(b)
        q=out/'frozen_source'/name;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(b)
    write(out/'registration.json',dict(contract=dict(schema='uav.onboard_response.development.v1',
        component_demo=True,seed=seed,utc=utc(),field='uniform -100dBm, no dynamic source',
        limits=dict(wall_s=300,evidence_bytes=100_000_000,model_calls=0,GPU_s=0,training=False)),implementation=hashes))
    error=None
    try:
        record=execute(UniformLowFixture(),seed,'paper_probe_retreat',wall_s=240.)
        record['component_demo']=True
        write(out/'flights/paper_probe_retreat.json',record);export(record,out/'paper_probe_retreat.gif')
        write(out/'results.json',dict(metrics=record['metrics'],failure=record['failure'],component_demo=True))
        report=verify(record,out/'paper_probe_retreat.gif')
        for name,sha in hashes.items():assert digest((ROOT/name).read_bytes())==sha
        assert sum(p.stat().st_size for p in out.rglob('*') if p.is_file())<=100_000_000
        write(out/'verification.json',report)
    except BaseException as exc:error=dict(type=type(exc).__name__,message=str(exc));raise
    finally:write(out/'closed.json',dict(utc=utc(),error=error,component_demo=True))
    return out
