"""Resume the released author verifier from an exact recorded prefix under its native session budgets."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import probe
from inspect_adapter import digest


def run(args):
    protocol=json.loads(args.protocol.read_bytes())
    assert protocol["continuation_code"]==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    old=json.loads((args.initial/"live"/args.case/"PUBLIC.json").read_bytes())
    assert digest(old)==protocol["initial_snapshots"][args.case]
    assert all(r["status"]=="COMPLETE" for r in old["receipts"])
    old_dir=args.initial/"physical"/args.case
    original_journal=probe.Journal
    class Continuation(original_journal):
        def transact(self,req,timeout):
            if self.calls>=old["calls"]:
                if old["status"]!="registered_budget":
                    raise AssertionError("The already completed author run requested an unregistered extra call")
                return super().transact(req,timeout)
            where,how=self.folder,self.replay
            self.folder,self.replay=old_dir,True
            try:
                result=super().transact(req,timeout)
                assert self.audit[-1]==old["receipts"][self.calls-1]
                return result
            finally:
                self.folder,self.replay=where,how
    probe.Journal=Continuation
    try:
        probe.run(args)
    finally:
        probe.Journal=original_journal
    mode="offline" if args.replay else "live"
    fresh=json.loads((args.work/mode/args.case/"PUBLIC.json").read_bytes())
    assert fresh["receipts"][:old["calls"]]==old["receipts"]
    assert fresh["conditions"]["within_seven"]==old["conditions"]["within_seven"]
    if old["status"]=="complete":
        assert fresh==old
    print("old prefix verified, extra calls",fresh["calls"]-old["calls"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for f in ("author","registry","parent","traces","work","protocol","initial"):
        cli.add_argument("--"+f,required=True,type=Path)
    cli.add_argument("--case",required=True)
    cli.add_argument("--replay",action="store_true")
    run(cli.parse_args())
