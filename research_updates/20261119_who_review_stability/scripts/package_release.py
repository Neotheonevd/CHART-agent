"""Build a byte-stable archive for the terminal-rejection treatment or for a fresh evidence bank."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import copyfile, copytree
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "runs/who_reproduction_20261119_01"
KIT = OUT / "kit"
SECRET = re.compile(rb"(?:\bsk-[A-Za-z0-9_-]{22,}|\bgithub_pat_[A-Za-z0-9_]{30,}|\bgh[pousr]_[A-Za-z0-9]{25,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----|Authorization['\x22]?:\s*['\x22]?Bearer\s+[A-Za-z0-9._-]{20,})", re.I)


def pack(directory, destination):
    def files():
        return sorted(p for p in directory.rglob("*") if p.is_file() and
                      "output" not in p.relative_to(directory).parts and "__pycache__" not in p.parts)
    pins = {}
    for f in files():
        if f.name.startswith(".env"):
            raise ValueError("Credential file in release")
        data = f.read_bytes()
        if SECRET.search(data):
            raise ValueError(f"Credential-shaped material in {f.relative_to(directory)}")
        if f != directory / "CHECKSUMS.json":
            pins[f.relative_to(directory).as_posix()] = sha256(data).hexdigest()
    (directory / "CHECKSUMS.json").write_bytes(json.dumps(pins,indent=2,sort_keys=True).encode())
    with ZipFile(destination,"w",compression=ZIP_DEFLATED,compresslevel=9) as archive:
        for f in files():
            entry = ZipInfo(f.relative_to(directory).as_posix(), date_time=(2026,11,19,0,0,0))
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry,f.read_bytes(),compress_type=ZIP_DEFLATED,compresslevel=9)
    with ZipFile(destination) as archive:
        assert archive.testzip() is None
        assert all(sha256(archive.read(name)).hexdigest() == digest for name,digest in pins.items())
    print(destination.name, len(pins)+1, "files", destination.stat().st_size, "bytes", sha256(destination.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=("kit","fresh","code"))
    part = parser.parse_args().part
    if part == "kit":
        for name in ("execution.py","grading.py","reproduce.py","README.md"):
            copyfile(HERE / name, KIT / name)
        copyfile(OUT / "replay/scores.json", KIT / "expected/scores.json")
        pack(KIT, OUT / "WhoWhen-reproduce.zip")
    elif part == "fresh":
        pack(OUT / "fresh_evidence", OUT / "WhoWhen-fresh-receipts.zip")
    else:
        minimal = OUT / "code_only"
        for name in ("source","scoring"):
            copytree(KIT / name, minimal / name, dirs_exist_ok=True)
        for name in ("inputs/cohort.json","inputs/protocol.json","expected/scores.json","expected/provenance.json"):
            (minimal / name).parent.mkdir(parents=True,exist_ok=True)
            copyfile(KIT / name,minimal / name)
        for name in ("execution.py","grading.py","reproduce.py","import_upstream.py"):
            copyfile(HERE / name,minimal / name)
        copyfile(HERE / "README_CODE.md",minimal / "README.md")
        if (minimal / "inputs/public.json").exists() or (minimal / "historical").exists():
            raise ValueError("Code-only distribution must omit all per-case inputs, requests and raw responses")
        pack(minimal,OUT / "WhoWhen-code.zip")
