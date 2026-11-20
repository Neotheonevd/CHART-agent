"""Rebuild both paired TRAIL verdicts and check that official-source scoring is byte identical."""
import argparse
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def main(a):
    release=a.release.resolve()
    sys.path.insert(0,str(release/"scripts"))
    import pair_trace as pair
    recorded=pair.read(release/"GITHUB_protocol.json")
    prefix="research_updates/20261120_trail_two_readings/"
    for name in ("scripts/pair_trace.py","PROTOCOL.json","FROZEN.json","CANDIDATES.json","USED_SLOTS.json"):
        data=(release/name).read_bytes()
        assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==recorded["checked_blobs"][prefix+name]
    with TemporaryDirectory() as tmp:
        work=Path(tmp)
        pair.generate(a.first,a.second,work)
        assert (work/"FROZEN.json").read_bytes()==(release/"FROZEN.json").read_bytes()
        (work/"GITHUB_protocol.json").write_bytes((release/"GITHUB_protocol.json").read_bytes())
        pair.grade(a.parent,a.labels,a.scorer,work)
        for name in ("SCORES.json","CASES.json","CANDIDATES.json","USED_SLOTS.json","PROTOCOL.json"):
            assert (work/name).read_bytes()==(release/name).read_bytes()
    print("Exact recomputation of two draw pairs, 117 official traces, all eight alternatives")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--release",type=Path,default=Path(__file__).resolve().parents[1])
    for n in ("first","second","parent","labels","scorer"):
        cli.add_argument("--"+n,type=Path,required=True)
    main(cli.parse_args())
