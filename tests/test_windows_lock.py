"""Exercise Windows inference ledger branch with a stand-in lock API."""
import types
import sys
from src.uav_em import io


def test_windows_ledger_locks_then_flushes_and_unlocks(tmp_path,monkeypatch):
    calls=[];fake=types.SimpleNamespace(LK_LOCK=1,LK_UNLCK=2,locking=lambda fd,op,n:calls.append((op,n)))
    monkeypatch.setattr(io.sys,'platform','win32');monkeypatch.setitem(sys.modules,'msvcrt',fake)
    path=tmp_path/'ledger.json'
    with io.locked_file(path) as f:f.write('{"requests":1}')
    assert path.read_text()=='{"requests":1}' and calls==[(1,1),(2,1)]
