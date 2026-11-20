"""Immutable local records and the project's audited DeepSeek transport."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("COREX_TRANSFER_ROOT", HERE.parents[1])).resolve()
OUT = Path(os.environ.get("COREX_TRANSFER_WORK", ROOT / "runs/cross_task_one_read_20261120_01")).resolve()
PREMISE = ROOT / "runs/who_shared_premise184_20261120_01/release_download"
NATIVE = ROOT / "runs/tau2_evidence_choice_20261119_01/release_download"
TRAIL = ROOT / "runs/trail_fresh_prefix117_20261119_01/release_download"
VALUES = ROOT / "runs/trail_value_use117_20261119_01/release_download"
RAW_TRAIL = ROOT.parent / "ceri-research/inputs/trail_official148_0ffbed9_20261116/benchmarking/data/GAIA"
PREFIX = "research_updates/20261120_cross_task_one_read/"


def read(path):
    return json.loads(path.read_bytes())


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def key(obj):
    return hash_bytes(canonical(obj))


def sha(path):
    return hash_bytes(path.read_bytes())


def save(path, obj):
    data = canonical(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == data, path
    else:
        tmp = path.with_suffix(".pending")
        tmp.write_bytes(data)
        tmp.replace(path)
    return hash_bytes(data)


def who_api():
    os.environ.setdefault("COREX_STUDY_ROOT", str(ROOT))
    sys.path.insert(0, str(PREMISE / "scripts"))
    import premise_run
    return premise_run


def enable_wire(live):
    api = who_api()
    api.initialize()
    if live:
        api.configure()
    return api


def call(api, folder, instruction, payload, live, remaining=360000):
    body = dict(model="deepseek-flash", temperature=0.0, max_tokens=4096, thinking={"type": "disabled"},
                response_format={"type":"json_object"}, messages=[
                    {"role":"system","content":instruction},
                    {"role":"user","content":canonical(payload).decode()}])
    raw, meter = api.dispatch("live" if live else "replay", folder, body, remaining)
    return api.completion(raw), meter


def threaded(function, values, workers, description):
    values = list(values)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = []
        for i, result in enumerate(pool.map(function, values), 1):
            results.append(result)
            if i == len(values) or i % 40 == 0:
                print(description, i, "/", len(values), flush=True)
    return results


def verify_registration():
    manifest = read(OUT / "PROTOCOL.json")
    files = read(OUT / "GITHUB_protocol.json")["checked_blobs"]
    for path in ("PROTOCOL.json", *("scripts/" + k for k in manifest["source_code"])):
        f = OUT / path if path == "PROTOCOL.json" else HERE / Path(path).name
        raw = f.read_bytes()
        assert hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() == files[PREFIX + path]
    return manifest
