"""Prospectively amend the missing JSON-mode keyword while preserving the original ledger."""
import argparse
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import study_io as io
import source_repair


def register():
    io.verify_registration()
    original = io.read(io.OUT/"local_native/native_plans.json")
    status = Counter()
    total = 0
    for pair, record in original.items():
        (path,) = (io.OUT/"wire/source_plans"/pair/"slot_00").glob("attempt_*/api.json")
        journal = io.read(path)
        (receipt,) = journal["receipts"]
        assert not record["questions"] and record["meter"]["request"]==receipt["request_hash"]
        assert receipt["http_status"]==400 and not record["meter"].get("id_hash")
        status[str(receipt["http_status"])]+=1
        total+=journal["unknown_reserved_tokens"]
    assert status=={"400":21} and total==126816
    io.save(io.OUT/"SOURCE_FORMAT_AMENDMENT.json",dict(previous_requests=status,previous_unknown_reserve=total,
        previous_meters={k:v["meter"] for k,v in original.items()},
        source=io.sha(Path(__file__)),original_source=io.sha(Path(source_repair.__file__)),
        observed="The 21 source planning requests each received HTTP 400 with no usable model reply. The original system instruction specified an object but omitted the word JSON required by the provider's JSON mode. No target inference took place.",
        change="Append a literal JSON output reminder to the already registered source planning instructions. Use a separate immutable directory, new request hashes and the original frozen native worlds. Count all prior unresolved reserves. Require actual training evidence and usable plans before target inference."))


def execute(live,workers):
    root=io.OUT
    io.verify_registration()
    amendment=io.read(root/"SOURCE_FORMAT_AMENDMENT.json")
    assert amendment["source"]==io.sha(Path(__file__)) and amendment["original_source"]==io.sha(Path(source_repair.__file__))
    assert "SOURCE_FORMAT_AMENDMENT.json" in " ".join(io.read(root/"GITHUB_format.json")["checked_blobs"])
    io.OUT=root/"source_corrected"
    for split in ("training","evaluation"):
        for kind in ("rows","raw"):
            name=split+"_"+kind+".json"
            io.save(io.OUT/"local_native"/name,io.read(root/"local_native"/name))
    source_repair.PLAN+="\nReturn the specified JSON object."
    source_repair.inspect_sources(live,workers)
    trained=io.read(io.OUT/"NATIVE_CALIBRATION.json")
    if sum(sum(v.values()) for v in trained.values())==0:
        raise RuntimeError("Source produced no eligible calibrated observations")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("register","live","replay"))
    cli.add_argument("--workers",type=int,default=20,choices=range(1,33))
    args=cli.parse_args()
    register() if args.stage=="register" else execute(args.stage=="live",args.workers)
