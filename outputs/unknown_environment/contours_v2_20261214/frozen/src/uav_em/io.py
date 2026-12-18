"""Deterministic JSON, checksums and exclusive evidence writes."""
import hashlib,json,time,sys
from contextlib import contextmanager
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def wire(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(value):return hashlib.sha256(value if isinstance(value,bytes) else wire(value)).hexdigest()
def read(path):return json.loads(Path(path).read_bytes())
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:stream.write(wire(value))
def utc():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.pending');temporary.write_bytes(wire(value));temporary.replace(path)

@contextmanager
def locked_file(path):
    """Linux worker ledger; importing the package also works on Windows."""
    with Path(path).open('a+') as stream:
        if sys.platform=='win32':
            import msvcrt
            stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_LOCK,1)
            try:yield stream
            finally:stream.flush();stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            return
        try:
            import fcntl
        except ImportError as exc:
            raise RuntimeError('Training supervision requires Linux or WSL2; replay/check/config also work locally') from exc
        fcntl.flock(stream,fcntl.LOCK_EX)
        try:yield stream
        finally:fcntl.flock(stream,fcntl.LOCK_UN)
