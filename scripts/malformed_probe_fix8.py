#!/usr/bin/env python3
"""Raw malformed probe: open+close and open+ingest, measure after close.
Writes JSON lines to stdout. For AC2 receipt."""
import hashlib
import os
import pathlib
import shutil
import tempfile
import logging
import sys

def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def probe_one(fixture_src, label, with_ingest=False):
    tmpdir = tempfile.mkdtemp()
    db_path = pathlib.Path(tmpdir) / "test.db"
    shutil.copy(fixture_src, db_path)
    sha_before = sha(db_path)
    home = tempfile.mkdtemp()
    # import inside
    sys.path.insert(0, os.getcwd())
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.engine import LCMEngine
    logging.basicConfig(level=logging.WARNING)
    raised = None
    warned = False
    # capture logs
    import logging as lg
    recs = []
    h = type('H',(lg.Handler,),{'emit': lambda self,r: recs.append(r)})()
    lg.getLogger().addHandler(h)
    try:
        try:
            eng = LCMEngine(config=LCMConfig(database_path=str(db_path)), hermes_home=home)
            if with_ingest:
                try:
                    eng.ingest([{"role":"user","content":"needle probe"}])
                except Exception as e:
                    raised = f"ingest:{type(e).__name__}:{e}"
            eng._close_storage()
            # if we got here, no RuntimeError
            raised = raised or "no_raise"
        except RuntimeError as e:
            raised = f"RuntimeError:{e}"
        except Exception as e:
            raised = f"{type(e).__name__}:{e}"
    finally:
        lg.getLogger().removeHandler(h)
    sha_after = sha(db_path)
    wal = pathlib.Path(str(db_path)+"-wal")
    shm = pathlib.Path(str(db_path)+"-shm")
    warned = any("corrupt" in getattr(r,'message','').lower() or "corrupt" in str(getattr(r,'msg','')).lower() for r in recs)
    # fallback to message check
    if not warned:
        warned = any("corrupt" in str(r).lower() for r in recs)
    print(f'{{"label":"{label}","ingest":{str(with_ingest).lower()},"sha_before":"{sha_before}","sha_after":"{sha_after}","unchanged":{str(sha_before==sha_after).lower()},"wal_exists":{str(wal.exists()).lower()},"shm_exists":{str(shm.exists()).lower()},"raised":{repr(raised)},"warned":{str(warned).lower()}}}')

if __name__ == "__main__":
    import pathlib as pl
    cand_a = "/tmp/fixture-a.db.bytecopy"
    cand_b = "/tmp/fixture-b.db.bytecopy"
    alt_a = "/tmp/fixtures/corrupt-a/default.db.bytecopy"
    alt_b = "/tmp/fixtures/corrupt-b/default.db.bytecopy"
    def pick(*ps):
        for p in ps:
            if pl.Path(p).exists():
                return p
        return None
    a = pick(cand_a, alt_a)
    b = pick(cand_b, alt_b)
    for src, label in [(a, "fixture_a"), (b, "fixture_b")]:
        if src is None:
            print(f'{{"label":"{label}","skip":"no fixture"}}')
            continue
        probe_one(src, label, with_ingest=False)
        probe_one(src, label, with_ingest=True)
