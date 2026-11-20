"""Exercise the production HTTP codec, a confirmed mid-phase restart, and idempotent full replay."""
from functools import lru_cache
import os
from pathlib import Path
import tempfile
import urllib.request
from unittest.mock import patch

from grouped import trial


class Checkpoint(Exception):
    pass


def verify():
    runner, a, s, wire = trial.runner, trial.a, trial.s, trial.wire
    rows, caps = trial.verify()
    assert all(s.sha(trial.OUT/k)==v for k,v in s.load(trial.OUT/"PREDICTIONS_FROZEN.json").items())
    frozen=s.load(trial.OUT/"PREDICTIONS.json")
    expected=s.load(trial.OUT/"SCHEDULES.json")["eighth_indexed"]
    pubs={r["case"]:s.public_case(r) for r in rows}
    binding=s.sha(trial.OUT/"PROTOCOL.json")
    codec=a.e.http_library()
    with s.offline(),tempfile.TemporaryDirectory(dir=trial.HERE) as tmp:
        folder=Path(tmp)
        fixture=wire.HTTPFixture(wire.PhysicalBytes(a.parent.parent.ProposalSources()))
        @lru_cache(maxsize=None)
        def exchange(case):
            return a.e.durable.AuditedExchange(folder/"http"/case,codec,wire.TEST_ENV)

        def halt_after_receipt(*args):
            # read_view runs only after the corresponding durable reservation has been settled.
            check=original(*args)
            assert check[1]["request"]==args[-2].key and check[1]["response"]
            raise Checkpoint

        def execute(backend):
            return runner.execute(rows,pubs,backend,folder/"ledgers",caps,binding,8,"indexed")

        original=runner.read_view
        with wire.file_boundary(),patch.dict(os.environ,{wire.TEST_ENV:"offline-fixture-value"}),patch.object(urllib.request,"urlopen",fixture):
            with patch.object(runner,"read_view",side_effect=halt_after_receipt):
                try:
                    execute(exchange)
                except Checkpoint:
                    interrupted=len(fixture.sent)
                else:
                    raise AssertionError("Expected interruption after a physically completed blind read")
            assert interrupted>0
            exchange.cache_clear()
            cells, schedule=execute(exchange)
        assert schedule==expected
        all_requests=[]
        for r in frozen:
            case=r["case"]; result=cells[case]; path=r["paths"]["eighth_indexed"]
            assert result["status"]==path["status"] and result["assessment"]==path["assessment"]
            assert result["charges"]==[r["receipts"][k] for k in path["fees"]]
            for name,cell in result["arms"].items():
                assert r["arms"]["eighth_indexed_"+name]==cell
            all_requests.extend(path["fees"])
        from collections import Counter
        assert Counter(fixture.sent)==Counter(all_requests) and interrupted<len(all_requests)
        def forbidden(*_):
            raise AssertionError("Completed verification tried a new submission")
        with wire.file_boundary(),patch.object(urllib.request,"urlopen",side_effect=forbidden):
            recovered, recovered_schedule=execute(lambda _:forbidden)
        assert recovered==cells and recovered_schedule==schedule
    proof=dict(passed=True, entry_sha256=s.sha(Path(runner.__file__)), script_sha256=s.sha(Path(__file__)),
        protocol_sha256=binding,predictions_sha256=s.sha(trial.OUT/"PREDICTIONS.json"),cases=len(rows),
        codec_calls=len(all_requests),before_restart=interrupted,after_restart=len(all_requests)-interrupted,
        duplicated_after_interruption=0,completed_restart_submissions=0,
        tokens=sum(f["tokens"] for v in cells.values() for f in v["charges"]),new_remote_calls=0,new_cost_cny=0)
    dest=trial.OUT/"DEPLOYMENT_VERIFIED.json"
    if dest.exists() and s.load(dest)!=proof:
        raise ValueError("A different deployment check already exists")
    s.save(dest,proof);print(proof,flush=True)


if __name__=="__main__":
    verify()
