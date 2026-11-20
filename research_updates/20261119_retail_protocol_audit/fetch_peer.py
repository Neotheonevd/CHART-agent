"""Fetch the public-to-collaborators frozen Retail experiment from its specific private git tree."""
import base64
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent

COMMIT="bdffd3ccfeabd8c48f3844e0476269a8298c4bb4"
PREFIX="v28_upgrade/experiments/retail_40of40_20261118/"
OUT=HERE.parents[1]/"runs/tau2_retail_protocol_crosswalk_20261119_01/peer"


def api(path):
    proc=subprocess.run(["gh","api","repos/Neotheonevd/corex-rsi/"+path],capture_output=True,timeout=75)
    if proc.returncode: raise RuntimeError(proc.stderr.decode(errors="replace")[:300])
    return json.loads(proc.stdout)


def fetch(output):
    tree=api(f"git/trees/{COMMIT}?recursive=1")
    assert not tree["truncated"]
    files=[(r["path"].removeprefix(PREFIX),r["sha"]) for r in tree["tree"]
           if r["type"]=="blob" and r["path"].startswith(PREFIX)]
    def read(item):
        name,digest=item
        dest=output/name
        if dest.exists():
            data=dest.read_bytes()
        else:
            data=base64.b64decode(api("git/blobs/"+digest)["content"])
        assert sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==digest
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(data)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(read,files))
    print(len(files),"verified files",COMMIT,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,default=OUT)
    fetch(cli.parse_args().out)
