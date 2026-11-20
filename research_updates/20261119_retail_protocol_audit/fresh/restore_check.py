"""Check a local SDK evidence ZIP by replaying from a newly created directory with the network disabled."""
import argparse
from pathlib import Path, PurePosixPath
import socket
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import audit_retail
import run_pair as run


def restore(arm):
    original=run.OUT
    expected=run.read(original/arm/"LOCAL_EVIDENCE.json")
    package=original/(arm+"_sdk_evidence.zip")
    assert run.sha(package)==expected["sha256"]
    with TemporaryDirectory(dir=original) as path:
        restored=Path(path).resolve()
        assert restored.parent==original.resolve()
        with ZipFile(package) as archive:
            assert archive.testzip() is None and len(archive.namelist())==expected["files"]
            for member in archive.namelist():
                relative=PurePosixPath(member)
                assert not relative.is_absolute() and ".." not in relative.parts and "\\" not in member and ":" not in member
                target=restored.joinpath(*relative.parts).resolve()
                assert target.is_relative_to(restored)
                target.parent.mkdir(parents=True,exist_ok=True)
                with target.open("xb") as out:
                    out.write(archive.read(member))
        with patch.object(run,"OUT",restored), \
             patch.object(socket.socket,"connect",side_effect=AssertionError("Offline restore")), \
             patch.object(socket.socket,"connect_ex",side_effect=AssertionError("Offline restore")):
            audit_retail.audit(arm,None)
        fresh=run.read(restored/arm/"AUDIT.json")
        assert fresh["calls"]==expected["audited_receipts"]
        checks={f:run.sha(restored/arm/f) for f in ("AUDIT.json","RECEIPTS_HASHED.json")}
        assert all(digest==run.sha(original/arm/f) for f,digest in checks.items())
    run.save(original/arm/"RESTORE_CHECK.json",dict(replayed_cases=fresh["n"],scored=fresh["scored"],
             successes=fresh["successes"],calls=fresh["calls"],tokens=fresh["tokens"],
             files=expected["files"],archive_sha256=expected["sha256"],checks=checks,
             result="A clean-directory offline replay on the same host matched the published score and per-request records."))
    print(arm,"restored from evidence ZIP:",fresh["successes"],"/",fresh["n"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=run.ARMS)
    restore(parser.parse_args().arm)
