"""Own one learning worker, monitor only its PID, close before display/export."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from .io import ROOT,read,write,utc
from .learning import freeze,finish


def main(config_path):
    out,config=freeze(config_path);started=time.time();memory=[];reason='completed';worker=None
    env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    with (out/'worker.log').open('xb') as log:
        worker=subprocess.Popen([sys.executable,'-B','-m','src.uav_em.learning','--config',str(Path(config_path).resolve())],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        write(out/'owned_worker.json',dict(pid=worker.pid,unix=started))
        try:
            while worker.poll() is None:
                elapsed=time.time()-started
                if elapsed>config['resources']['gpu_wall_s']-45.:
                    reason='owned service wall exhausted';break
                raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
                own=[float(row.split(',')[1]) for row in raw.splitlines() if row.split(',')[0].strip()==str(worker.pid)]
                if own:
                    memory.append(dict(unix=time.time(),MiB=own[0]))
                    if own[0]>config['resources']['owned_memory_MiB']:
                        reason='owned memory exceeded registered limit';break
                time.sleep(2.)
            if worker.poll() is not None and worker.returncode:reason='worker stopped; inspect original error'
        except BaseException as exc:reason=type(exc).__name__+': '+str(exc)
        finally:
            if worker.poll() is None:
                write(out/'fault_stop.json',dict(reason=reason,unix=time.time()))
                worker.send_signal(signal.SIGUSR1)
                try:worker.wait(timeout=30.)
                except subprocess.TimeoutExpired:
                    worker.terminate();worker.wait(timeout=10.)
    elapsed=time.time()-started
    finished=read(out/'worker_finished.json') if (out/'worker_finished.json').exists() else dict(error='no worker finish record',result={})
    write(out/'gpu_closed.json',dict(pid=worker.pid,returncode=worker.returncode,reason=reason,
        owned_service_wall_s=elapsed,peak_owned_MiB=max([m['MiB'] for m in memory] or [0]),memory=memory))
    write(out/'closed.json',dict(utc=utc(),registered_eval_flights=16,
        recorded_eval_flights=finished.get('result',{}).get('recorded_eval_flights',sum(len(v['files']) for v in read(out/'replay_inputs.json').values()) if (out/'replay_inputs.json').exists() else 0),
        worker=finished,reason=reason,total_wall_s=time.time()-read(out/'started.json')['unix'],owned_service_wall_s=elapsed,
        all_owned_services_stopped=worker.poll() is not None,old_budgets_reopened=False))
    result=finish(out)
    print('Learning delivery',out,'updates',finished.get('result',{}).get('optimizer_updates',0),flush=True)
    if finished.get('error') or reason!='completed':raise RuntimeError('learning stopped; original error and evidence retained: '+str(finished.get('error') or reason))
    return result
