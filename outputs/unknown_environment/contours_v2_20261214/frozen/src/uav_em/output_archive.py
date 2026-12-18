"""Byte-verified archival of closed output directories and isolated restoration."""
import hashlib
import re
import shutil
import tarfile
from pathlib import Path

from .io import ROOT, read, write, atomic, utc


KEEP = {'current', 'qwen17_local_progress', 'dyn_nodes_online_001', 'dyn_nodes_online_001_review',
        'scouting_trial_v1_20261208', 'static_mapping_components_20261207',
        'dual_sampling_v2_frontguard_fix_20261207', 'multitask_numeric_v1_20261208'}


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def archive(archive_id, root=ROOT):
    root = Path(root)
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{2,70}', archive_id):
        raise ValueError('fresh simple archive ID required')
    folder = root / 'assets/history' / archive_id
    folder.mkdir(parents=True, exist_ok=False)
    selected = sorted(p for p in (root / 'outputs').iterdir() if p.is_dir() and p.name not in KEEP)
    files = {}
    registrations = []
    for directory in selected:
        if directory.is_symlink():
            raise ValueError('output directory symlinks require explicit handling')
        for path in sorted(directory.rglob('*')):
            if path.is_symlink():
                raise ValueError('archive will not follow symlinks')
            if path.is_file():
                files[str(path.relative_to(root))] = dict(bytes=path.stat().st_size, sha256=checksum(path))
        registration = directory / 'registration.json'
        if registration.exists():
            contract = read(registration).get('contract', {})
            seeds = contract.get('seeds', []) + ([contract['seed']] if 'seed' in contract else [])
            registrations.append(dict(run_id=directory.name, eval_seeds=seeds, train_seeds=[], closed=True,
                                      archive=str(folder.relative_to(root) / 'outputs.tar.gz')))
    manifest = dict(utc=utc(), directories=[p.name for p in selected], keep=sorted(KEEP), files=files)
    write(folder / 'manifest.json', manifest)
    package = folder / 'outputs.tar.gz'
    with tarfile.open(package, 'x:gz', compresslevel=2) as stream:
        for name in files:
            stream.add(root / name, arcname=name, recursive=False)
    found = set()
    with tarfile.open(package, 'r:gz') as stream:
        for member in stream:
            expected = files[member.name]
            if not member.isfile() or member.size != expected['bytes']:
                raise ValueError('unexpected archive member')
            h = hashlib.sha256()
            source = stream.extractfile(member)
            for block in iter(lambda: source.read(1024 * 1024), b''):
                h.update(block)
            if h.hexdigest() != expected['sha256']:
                raise ValueError('archive content differs: ' + member.name)
            found.add(member.name)
    if found != set(files):
        raise ValueError('archive file population differs')
    for name, expected in files.items():
        if (root / name).stat().st_size != expected['bytes'] or checksum(root / name) != expected['sha256']:
            raise ValueError('output changed before deletion: ' + name)
    package_sha = checksum(package)
    write(folder / 'verified.json', dict(archive_sha256=package_sha, bytes=package.stat().st_size,
                                       all_members_verified=True, original_bytes=sum(v['bytes'] for v in files.values())))
    # Keep registered scene IDs closed even after their output directories leave the active view.
    registry_path = root / 'assets/history/closed_runs.json'
    registry = read(registry_path)
    write(folder / 'closed_runs_before.json', registry)
    existing = {row['run_id'] for row in registry['runs']}
    registry['runs'].extend(row for row in registrations if row['run_id'] not in existing)
    atomic(registry_path, registry)
    for directory in selected:
        shutil.rmtree(directory)
    write(folder / 'completed.json', dict(utc=utc(), removed_directories=[p.name for p in selected],
                                          retained_bytes_in_archive=True))
    index = root / 'outputs/ARCHIVE_INDEX.md'
    with index.open('a') as stream:
        stream.write(f'\n## {archive_id}\n\n旧实验逐文件SHA/长度核验后封包并清走工作目录。原始失败及冻结代码仍在封包中。\n\n')
        stream.write(f'封包：`{folder.relative_to(root) / package.name}`，SHA256 `{package_sha}`。\n\n')
        stream.write('目录：' + '、'.join(p.name for p in selected) + '。\n\n')
        stream.write(f'恢复到全新目录：`.venv/bin/python run.py restore-outputs {folder.relative_to(root)} --out temp/restored_{archive_id}`\n')
    return folder


def restore(folder, out):
    folder, out = Path(folder), Path(out)
    package = folder / 'outputs.tar.gz'
    if checksum(package) != read(folder / 'verified.json')['archive_sha256']:
        raise ValueError('archive SHA mismatch')
    manifest = read(folder / 'manifest.json')['files']
    out.mkdir(parents=True, exist_ok=False)
    found = set()
    with tarfile.open(package, 'r:gz') as stream:
        for member in stream:
            if member.name not in manifest or not member.isfile():
                raise ValueError('unexpected archive member')
            relative = Path(member.name)
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('unsafe archive path')
            target = out / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as destination:
                shutil.copyfileobj(stream.extractfile(member), destination)
            expected = manifest[member.name]
            if target.stat().st_size != expected['bytes'] or checksum(target) != expected['sha256']:
                raise ValueError('restored bytes differ')
            found.add(member.name)
    if found != set(manifest):
        raise ValueError('restored population differs')
    return out
