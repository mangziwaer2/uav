"""Verify and seal raw experiment evidence after all owned processes stop."""
import hashlib,json,tarfile
from pathlib import Path
from .io import read,wire,digest,write

RAW_FOLDERS=('requests','receipts','event_progress','source_progress','checkpoints','partial_evidence','frozen_source','gp_reference/frozen_source')


def public_data(folder,out):
    folder=Path(folder);out=Path(out)
    if (folder/'raw_evidence.tar.xz').exists():return dict(status='already_sealed_existing_dataset_preserved')
    rows=[]
    for path in sorted((folder/'requests').glob('*.json')):
        receipt=folder/'receipts'/path.name
        if not receipt.exists():continue
        request=read(path);reply=read(receipt)
        rows.append(dict(id=path.stem,messages=request['messages'],response=reply.get('content'),transport_error=reply.get('error'),request_sha256=reply['request_sha256'],usage={k:reply.get(k) for k in ('prompt_tokens','completion_tokens')},optimal_teacher_label=False,origin='real_local_model'))
    (out/'training_public.jsonl').write_bytes(b''.join(wire(row)+b'\n' for row in rows))
    return dict(rows=len(rows),automatic_teacher_qualification=False,training_performed=False)


def seal(folder):
    folder=Path(folder).resolve()
    if not (folder/'closed.json').exists():raise RuntimeError('close the experiment before sealing')
    if folder.parent.name!='outputs':raise ValueError('only a single outputs run may be sealed')
    archive=folder/'raw_evidence.tar.xz'
    if archive.exists():raise FileExistsError('raw evidence already sealed')
    roots=[folder/name for name in RAW_FOLDERS if (folder/name).exists()]
    roots += [p for p in folder.rglob('*') if p.is_dir() and p.name in ('checkpoints','event_progress','source_progress','partial_evidence','events','claims')]
    if (folder/'episodes/train').exists():roots.append(folder/'episodes/train')
    roots=[p for p in sorted(set(roots)) if not any(q!=p and q in p.parents for q in roots)]
    paths=sorted({p for root in roots for p in root.rglob('*') if p.is_file()})
    index={str(p.relative_to(folder)):dict(sha256=digest(p.read_bytes()),bytes=p.stat().st_size) for p in paths}
    before={str(p.relative_to(folder)):digest(p.read_bytes()) for p in folder.rglob('*') if p.is_file()}
    write(folder/'scientific_manifest.json',dict(files=before,raw_logical_paths_may_be_in_archive=True))
    with tarfile.open(archive,'x:xz',preset=3) as tar:
        for path in paths:tar.add(path,arcname=str(Path('outputs')/folder.name/path.relative_to(folder)),recursive=False)
    found=set()
    with tarfile.open(archive,'r:xz') as tar:
        for member in tar:
            relative=str(Path(member.name).relative_to(Path('outputs')/folder.name))
            expected=index[relative];stream=tar.extractfile(member)
            checksum=hashlib.sha256();size=0
            for block in iter(lambda:stream.read(1024*1024),b''):checksum.update(block);size+=len(block)
            assert size==expected['bytes'] and checksum.hexdigest()==expected['sha256']
            found.add(relative)
    assert found==set(index)
    write(folder/'archive_index.json',dict(archive_sha256=digest(archive.read_bytes()),files=index,verified_bytes=True))
    # All bytes were read back and checked before any original is removed.
    for path in paths:
        assert digest(path.read_bytes())==index[str(path.relative_to(folder))]['sha256'];path.unlink()
    for root in roots:
        for directory in sorted((p for p in root.rglob('*') if p.is_dir()),key=lambda p:len(p.parts),reverse=True):directory.rmdir()
        if root.exists():root.rmdir()
    return dict(files=len(index),archive_bytes=archive.stat().st_size,archive_sha256=digest(archive.read_bytes()))
