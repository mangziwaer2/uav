"""Prior-assisted point-sensing navigation and preserved experiment/replay tools."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from .io import ROOT,read,digest


def doctor(model='4b'):
    """Inspect local setup without loading a model or starting an experiment."""
    from .inference import resolve_model_path
    packages={}
    for name in ('numpy','scipy','pytest','torch','transformers','accelerate','peft','Pillow','playwright'):
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    if packages['playwright'] is None:
        packages['playwright']=next((d.version+' (bundled)' for d in importlib.metadata.distributions(
            path=[str(ROOT/'temp/replay_browser_tools')]) if d.metadata['Name'].lower()=='playwright'),None)
    metadata=ROOT/'assets/model_provenance'/('Qwen3-1.7B.json' if model=='17b' else 'Qwen3-4B.json')
    try:snapshot=str(resolve_model_path(read(metadata)));model_error=None
    except FileNotFoundError as exc:snapshot=None;model_error=str(exc)
    return dict(python=sys.version.split()[0],executable=sys.executable,platform=sys.platform,
        packages=packages,model_snapshot=snapshot,model_error=model_error,
        local_inference_platform='CUDA; numeric GP and GIF export also work on CPU',model_loaded=False,scientific_run_started=False)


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
    contour=commands.add_parser('contours',help='equivalent contour hypotheses and two-panel replay')
    contour.add_argument('run_id')
    contour.add_argument('--stage',required=True,choices=['prepare','numeric','guided','audit','render','previous'])
    fork=commands.add_parser('fork-course',help='matched street forks and observed branch expansion')
    fork.add_argument('run_id')
    fork.add_argument('--stage',required=True,choices=['prepare','numeric','guided','audit','render'])
    ray=commands.add_parser('turn-bound',help='reachable turns with cost bound certificates')
    ray.add_argument('run_id')
    ray.add_argument('--stage',required=True,choices=['prepare','execute','audit','render'])
    tree=commands.add_parser('alarm-tree',help='point-only two-stage planning trial')
    tree.add_argument('run_id')
    tree.add_argument('--stage',required=True,choices=['prepare','numeric','guided','audit','render'])
    value=commands.add_parser('point-voi',help='offline single-observation value on saved point-flight candidates')
    value.add_argument('flight')
    value.add_argument('--out',required=True)
    fly=commands.add_parser('fly',help='one independent dynamic flight: register, simulate, GP/LLM loop, save GIF')
    fly.add_argument('run_id');fly.add_argument('--seed',type=int,required=True)
    fly.add_argument('--actor',choices=['4b','17b','numeric_gp','online'],default='4b')
    fly.add_argument('--with-sources',action='store_true',help='also optimize equivalent sources; results excluded from GP warnings and route choice')
    fly.add_argument('--adapter',help='matching delivered PEFT adapter; inference only')
    fly.add_argument('--dtype',choices=['auto','bfloat16','float16'],default='auto')
    replay_options=fly.add_mutually_exclusive_group()
    replay_options.add_argument('--html',dest='gif_only',action='store_false',help='also export HTML and verify it in Chromium')
    replay_options.add_argument('--gif-only',dest='gif_only',action='store_true',help=argparse.SUPPRESS)
    fly.set_defaults(gif_only=True)
    onboard=commands.add_parser('fly-onboard',help='single-UAV onboard brake/retreat and colored paper-probe comparison')
    onboard.add_argument('run_id');onboard.add_argument('--seed',type=int,required=True)
    onboard_audit=commands.add_parser('audit-onboard',help='read-only audit and color-scale comparison of saved onboard flights')
    onboard_audit.add_argument('folder');onboard_audit.add_argument('--out',required=True)
    restore=commands.add_parser('restore-outputs',help='SHA-check an output archive and restore into a fresh isolated directory')
    restore.add_argument('folder');restore.add_argument('--out',required=True)
    moving=commands.add_parser('moving-city',help='one frozen slow moving source and matched A* replan-policy comparison')
    moving.add_argument('run_id')
    moving.add_argument('--stage',choices=['execute','render'],required=True)
    recent=commands.add_parser('recent-city',help='causal recent-map comparison with one external scientific actor request')
    recent.add_argument('run_id')
    recent.add_argument('--stage',choices=['prepare','request','accept','numeric','execute','report','audit','render'],required=True)
    recent.add_argument('--case',choices=['development','validation'])
    point=commands.add_parser('point-flight',help='point-only flight with cached routes during network loss')
    point.add_argument('run_id')
    point.add_argument('--stage',choices=['prepare','fixed','numeric','assisted','render','audit'],required=True)
    unified=commands.add_parser('navigate',help='initial spectrum prior, persistent point memory and warning-guided LLM branches')
    unified.add_argument('run_id')
    unified.add_argument('--stage',choices=['prepare','execute','audit','render'],required=True)
    unified.add_argument('--initial-spectrum',choices=['known','none'],default='known',help='initial spectrum availability for prepare')
    link_audit=commands.add_parser('audit-link',help='read-only saved-flight link margin and braking audit; no new flight')
    link_audit.add_argument('folder');link_audit.add_argument('--out',required=True)
    prepare_model=commands.add_parser('prepare-model',help='download and SHA-check pinned official 1.7B assets')
    prepare_model.add_argument('directory')
    commands.add_parser('check',help='run all active tests without model calls or registered scientific scenes')
    doctor_parser=commands.add_parser('doctor',help='inspect dependencies and local model path; no model load')
    doctor_parser.add_argument('--model',choices=['4b','17b'],default='4b')
    verify=commands.add_parser('verify-bundle',help='check all packaged bytes against MIGRATION_MANIFEST.json');verify.add_argument('folder',nargs='?',default=str(ROOT))
    commands.add_parser('replay',help='print the current delivered replay path')
    render=commands.add_parser('render',help='export GIFs from saved records; optional HTML');render.add_argument('folder');render.add_argument('--out');render.add_argument('--html',action='store_true')
    browser=commands.add_parser('audit-replay',help='inspect saved replay in Chromium');browser.add_argument('folder');browser.add_argument('--out')
    serve=commands.add_parser('serve',help='serve saved replay files locally');serve.add_argument('--port',type=int,default=8000)
    args=parser.parse_args(argv)
    if args.command=='fly':
        from .flight_run import run
        run(args.run_id,args.seed,args.actor,adapter=args.adapter,dtype=args.dtype,gif_only=args.gif_only,mode='sources' if args.with_sources else 'nodes_only')
    elif args.command=='fly-onboard':
        from .onboard_run import run
        print(run(args.run_id,args.seed))
    elif args.command=='audit-onboard':
        from .onboard_audit import review
        print(review(args.folder,args.out))
    elif args.command=='restore-outputs':
        from .output_archive import restore
        print(restore(args.folder,args.out))
    elif args.command=='moving-city':
        from .city_moving_run import run,render
        print({'execute':run,'render':render}[args.stage](args.run_id))
    elif args.command=='recent-city':
        from . import city_recent_run
        if args.stage in ('request','accept'):
            if args.case is None:parser.error('--case is required for actor requests and receipts')
            operation=city_recent_run.model_request if args.stage=='request' else city_recent_run.accept_response
            print(operation(args.run_id,args.case))
        elif args.stage=='numeric':print(city_recent_run.execute_saved(args.run_id,numeric_only=True))
        elif args.stage=='audit':
            from .city_recent_audit import audit
            print(audit(args.run_id))
        elif args.stage=='render' and (city_recent_run.location(args.run_id)/'latency_audit.json').exists():
            from .city_recent_audit import render
            print(render(args.run_id))
        else:
            operation={'prepare':city_recent_run.prepare,'execute':city_recent_run.execute_saved,
                       'report':city_recent_run.report,'render':city_recent_run.render}[args.stage]
            print(operation(args.run_id))
    elif args.command=='contours':
        from .contour_trial import run
        run(args.run_id,args.stage)
    elif args.command=='fork-course':
        from .fork_trial import run
        run(args.run_id,args.stage)
    elif args.command=='turn-bound':
        from .turn_bound import run
        run(args.run_id,args.stage)
    elif args.command=='alarm-tree':
        from .alarm_trial import run
        run(args.run_id,args.stage)
    elif args.command=='point-voi':
        from .point_recourse import review
        review(args.flight,args.out)
    elif args.command=='point-flight':
        from .point_flight import run
        run(args.run_id, args.stage)
    elif args.command=='navigate':
        from . import unified_navigation
        if args.stage=='prepare':print(unified_navigation.prepare(args.run_id,initial_spectrum=args.initial_spectrum))
        else:print(getattr(unified_navigation,args.stage)(args.run_id))
    elif args.command=='audit-link':
        from .link_audit import audit
        print(audit(args.folder,args.out))
    elif args.command=='prepare-model':
        from huggingface_hub import snapshot_download
        from .inference import verify_assets
        metadata=read(ROOT/'assets/model_provenance/Qwen3-1.7B.json')
        directory=Path(args.directory).expanduser().resolve()
        snapshot_download(metadata['model'],revision=metadata['revision'],local_dir=str(directory),
            allow_patterns=[r['file'] for r in metadata['files']]+['LICENSE','README.md'])
        os.environ['UAV_MODEL_PATH']=str(directory)
        report=directory/'UAV_ASSETS_VERIFIED.json'
        if report.exists():report=directory/('UAV_ASSETS_VERIFIED_'+str(__import__('time').time_ns())+'.json')
        verify_assets(metadata,report,lambda:None);print(report)
    elif args.command=='check':
        raise SystemExit(subprocess.call([sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider'],cwd=ROOT))
    elif args.command=='doctor':print(json.dumps(doctor(args.model),ensure_ascii=False,indent=2))
    elif args.command=='verify-bundle':print(json.dumps(verify_bundle(args.folder),ensure_ascii=False,indent=2))
    elif args.command=='replay':print(ROOT/read(ROOT/'outputs/current/pointer.json')['replay'])
    elif args.command=='render':
        registration=Path(args.folder)/'registration.json'
        schema=read(registration)['contract']['schema'] if registration.exists() else None
        if schema=='uav.onboard_response.development.v1':
            if args.html:parser.error('onboard response replay exports GIF/PNG only')
            from .onboard_replay import export_saved
            print(export_saved(args.folder,args.out or str(Path(args.folder).with_name(Path(args.folder).name+'_replay'))))
            return
        from .gif_replay import export_saved
        print(export_saved(args.folder,args.out,html=args.html))
    elif args.command=='audit-replay':
        from .browser import audit
        folder=Path(args.folder);audit(folder,args.out or folder.with_name(folder.name+'_review'))
    elif args.command=='serve':
        from functools import partial
        from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
        print(f'http://127.0.0.1:{args.port}/index.html',flush=True)
        with ThreadingHTTPServer(('127.0.0.1',args.port),partial(SimpleHTTPRequestHandler,directory=str(ROOT/'outputs'))) as server:server.serve_forever()

if __name__=='__main__':main()
