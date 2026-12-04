"""One entry for current 4B RL, configuration, saved replay and migration checks."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from .io import ROOT,read,digest


def doctor():
    """Inspect local setup without loading a model or starting an experiment."""
    from .rl_policy import resolve_model_path
    packages={}
    for name in ('numpy','scipy','pytest','torch','transformers','accelerate','peft','playwright'):
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    if packages['playwright'] is None:
        packages['playwright']=next((d.version+' (bundled)' for d in importlib.metadata.distributions(
            path=[str(ROOT/'temp/replay_browser_tools')]) if d.metadata['Name'].lower()=='playwright'),None)
    try:snapshot=str(resolve_model_path(read(ROOT/'assets/model_provenance/Qwen3-4B.json')));model_error=None
    except FileNotFoundError as exc:snapshot=None;model_error=str(exc)
    return dict(python=sys.version.split()[0],executable=sys.executable,platform=sys.platform,
        packages=packages,model_snapshot=snapshot,model_error=model_error,
        training_platform='Linux/WSL2 with CUDA and nvidia-smi',model_loaded=False,scientific_run_started=False)


def verify_bundle(folder):
    folder=Path(folder).resolve();manifest=read(folder/'MIGRATION_MANIFEST.json')
    for name,expected in manifest['files'].items():
        path=folder/name
        if not path.is_file() or path.stat().st_size!=expected['bytes'] or digest(path.read_bytes())!=expected['sha256']:
            raise ValueError('migration file missing or modified: '+name)
    return dict(valid=True,files=len(manifest['files']),bundle_id=manifest['bundle_id'],
                note='Verifies packaged files; does not inspect model weights or launch science')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    init=commands.add_parser('learn-init',help='create a fresh JSON and readable contract; no model call')
    init.add_argument('run_id');init.add_argument('--mode',choices=['gate','train'],default='train');init.add_argument('--seed-base',type=int,required=True)
    run=commands.add_parser('learn',help='freeze and execute a new 4B protocol; never resume a closed budget');run.add_argument('config')
    check=commands.add_parser('check-config',help='validate a learning config without loading a model');check.add_argument('config')
    commands.add_parser('check',help='run all active tests without model calls or registered scientific scenes')
    commands.add_parser('doctor',help='inspect dependencies and local model path; no model load')
    verify=commands.add_parser('verify-bundle',help='check all packaged bytes against MIGRATION_MANIFEST.json');verify.add_argument('folder',nargs='?',default=str(ROOT))
    commands.add_parser('replay',help='print the current delivered replay path')
    render=commands.add_parser('render',help='read-only export of saved flight records');render.add_argument('folder');render.add_argument('--out')
    browser=commands.add_parser('audit-replay',help='inspect saved replay in Chromium');browser.add_argument('folder');browser.add_argument('--out')
    serve=commands.add_parser('serve',help='serve saved replay files locally');serve.add_argument('--port',type=int,default=8000)
    args=parser.parse_args(argv)
    if args.command=='learn-init':
        from .learning import template,load_config,contract_text
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{2,63}',args.run_id):raise ValueError('choose a new simple run name')
        path=ROOT/'configs'/(args.run_id+'.json');contract=path.with_suffix('.contract.md')
        if path.exists() or contract.exists() or (ROOT/'outputs'/args.run_id).exists():raise FileExistsError('choose a fresh run_id; existing configuration/evidence is not overwritten')
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('x') as stream:json.dump(template(args.run_id,args.mode,args.seed_base),stream,ensure_ascii=False,indent=2);stream.write('\n')
        try:
            value=load_config(path)
            with contract.open('x') as stream:stream.write(contract_text(value))
        except Exception:path.unlink();raise
        print(path);print(contract)
    elif args.command=='learn':
        from .learning_service import main as learn
        learn(args.config)
    elif args.command=='check-config':
        from .learning import load_config
        value=load_config(args.config)
        print(json.dumps(dict(valid=True,run_id=value['run_id'],mode=value['mode'],flights=16,
            training_scenes=len(value['train_seeds']),resources=value['resources'],model=value['model']['id'],
            project_SFT=False,teacher_calls=0,closed=(ROOT/'outputs'/value['run_id']/'closed.json').exists()),ensure_ascii=False,indent=2))
    elif args.command=='check':
        raise SystemExit(subprocess.call([sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider'],cwd=ROOT))
    elif args.command=='doctor':print(json.dumps(doctor(),ensure_ascii=False,indent=2))
    elif args.command=='verify-bundle':print(json.dumps(verify_bundle(args.folder),ensure_ascii=False,indent=2))
    elif args.command=='replay':print(ROOT/read(ROOT/'outputs/current/pointer.json')['replay'])
    elif args.command=='render':
        from .replay import export
        print(export(args.folder,args.out))
    elif args.command=='audit-replay':
        from .browser import audit
        folder=Path(args.folder);audit(folder,args.out or folder.with_name(folder.name+'_review'))
    elif args.command=='serve':
        from functools import partial
        from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
        print(f'http://127.0.0.1:{args.port}/index.html',flush=True)
        with ThreadingHTTPServer(('127.0.0.1',args.port),partial(SimpleHTTPRequestHandler,directory=str(ROOT/'outputs'))) as server:server.serve_forever()

if __name__=='__main__':main()
