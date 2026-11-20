"""Replay the common Sauron prefix and reuse a subsequent receipt only for an identical request."""
import argparse
from collections import defaultdict,deque
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import probe
from inspect_adapter import digest,write


class IntegrityFailure(BaseException):
    pass


def request_bytes(req):
    body=json.loads(req.data)
    body.pop("reasoning_effort",None)
    body.update(temperature=0,thinking={"type":"disabled"},max_tokens=min(body["max_tokens"],4096))
    return json.dumps(body,ensure_ascii=False,separators=(",",":")).encode()


def run(args):
    protocol=json.loads(args.protocol.read_bytes())
    assert protocol["fork_code"]==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    old=json.loads((args.initial/"live"/args.case/"PUBLIC.json").read_bytes())
    assert digest(old)==protocol["initial_snapshots"][args.case]
    common=protocol["initial_common_calls"][args.case]
    hits=defaultdict(deque)
    for r in old["receipts"]:
        assert r["status"]=="COMPLETE"
        hits[r["request_sha256"]].append(r)
    physical=args.initial/"physical"/args.case
    journal=probe.Journal
    used=[]
    class ByWire(journal):
        def transact(self,req,timeout):
            raw=request_bytes(req)
            h=hashlib.sha256(raw).hexdigest()
            n=self.calls+1
            prior=hits[h][0] if hits[h] else None
            if n<=common and (not prior or prior["call"]!=n):
                raise IntegrityFailure("The common original prefix changed at call "+str(n))
            if n==common+1:
                if old["status"]=="complete" or h!=protocol["first_denied_hash"][args.case]:
                    raise IntegrityFailure("Divergence is not the verified first cap boundary")
            if prior and not self.replay:
                origin=physical/("%04d"%prior["call"])
                if (origin/"request.json").read_bytes()!=raw:
                    raise IntegrityFailure("A reusable body does not exactly match")
                new=self.folder/("%04d"%n)
                new.mkdir(exist_ok=False)
                shutil.copyfile(origin/"request.json",new/"request.json")
                shutil.copyfile(origin/"response.json",new/"response.json")
                within=self.within_seven and n<=7 and self.tokens+prior["reserve"]<=360000
                write(new/"STATUS.json",{**prior,"call":n,"within_seven":within})
                self.replay=True
                try:
                    reply=super().transact(req,timeout)
                finally:
                    self.replay=False
            else:
                reply=super().transact(req,timeout)
            if prior:
                hits[h].popleft()
                m=self.audit[-1]
                if any(m[k]!=prior[k] for k in ("request_sha256","response_sha256","id_hash","tokens","reserve")):
                    raise IntegrityFailure("Inherited physical receipt differs")
            used.append(prior["call"] if prior else None)
            return reply
    probe.Journal=ByWire
    try:
        probe.run(args)
    finally:
        probe.Journal=journal
    mode="offline" if args.replay else "live"
    dest=args.work/mode/args.case
    fresh=json.loads((dest/"PUBLIC.json").read_bytes())
    assert len(fresh["receipts"])==len(used)==fresh["calls"]
    assert fresh["receipts"][:common]==old["receipts"][:common]
    assert fresh["conditions"]["within_seven"]==old["conditions"]["within_seven"]
    if old["status"]=="complete":
        assert fresh==old
    write(dest/"REUSE.json",used)
    if args.replay:
        assert used==json.loads((args.work/"live"/args.case/"REUSE.json").read_bytes())
    print(mode,"native-prefix calls",common,"reused by exact wire",sum(x is not None for x in used),
          "new",used.count(None),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for f in ("author","registry","parent","traces","work","protocol","initial"):
        cli.add_argument("--"+f,required=True,type=Path)
    cli.add_argument("--case",required=True)
    cli.add_argument("--replay",action="store_true")
    run(cli.parse_args())
