"""Build a local SDK evidence archive per arm with an explicit file allowlist and verify it."""
import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import run_pair as run


def evidence_files(arm):
    prefix = run.OUT / arm / "full40"
    files = [run.OUT / "PROTOCOL.json", run.OUT / "PROTOCOL_FROZEN.json",
             run.OUT / (arm + "_runtime_check.json"), run.OUT / arm / "AUDIT.json",
             run.OUT / arm / "RECEIPTS_HASHED.json"]
    files.extend(prefix / name for name in ("RESULTS.json","BATCH_USAGE.json","PROTOCOL.json"))
    for index, task in enumerate(run.verify()["sample"]):
        case = prefix / run.ARMS[arm] / f"{index:03d}"
        record = run.read(case / "RESULT.json")
        assert record["task_id"] == task and record["scored"]
        files.extend(case / name for name in ("RESULT.json","TRAJECTORY.json","API_LEDGER.json"))
        if (case / "PRIVATE_NOTES.json").is_file():
            files.append(case / "PRIVATE_NOTES.json")
        for ordinal in range(1, record["calls"] + 1):
            slot = case / "sdk" / f"{ordinal:03d}"
            files.extend([slot / "request.json", slot / "response.json"])
    return {f.relative_to(run.OUT).as_posix(): f for f in files}


def pack(arm):
    files = evidence_files(arm)
    destination = run.OUT / (arm + "_sdk_evidence.zip")
    if not destination.exists():
        temporary = destination.with_suffix(".partial")
        with ZipFile(temporary, "x", compression=ZIP_DEFLATED) as archive:
            for name, source in sorted(files.items()):
                item = ZipInfo(name, date_time=(1980,1,1,0,0,0))
                item.compress_type = ZIP_DEFLATED
                archive.writestr(item, source.read_bytes())
        temporary.rename(destination)
    with ZipFile(destination) as archive:
        assert sorted(archive.namelist()) == sorted(files) and archive.testzip() is None
        for name, source in files.items():
            assert sha256(archive.read(name)).hexdigest() == run.sha(source)
    evidence = dict(sha256=run.sha(destination), bytes=destination.stat().st_size,
                    files=len(files), arm=arm, audited_receipts=run.read(run.OUT/arm/"AUDIT.json")["calls"],
                    retention="Full request fields and SDK-decoded responses retained locally.")
    run.save(run.OUT / arm / "LOCAL_EVIDENCE.json", evidence)
    print(arm, len(files), "archived files", evidence["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=run.ARMS)
    pack(p.parse_args().arm)
