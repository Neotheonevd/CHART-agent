"""Read a pinned PUBLIC GitHub blob and compare bytes; sends no local content."""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--local", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
url = "https://raw.githubusercontent.com/ag2ai/Agents_Failure_Attribution/f4d2b6da464a826580e59b3a0eae15ea2d642d7c/Who%26When/Algorithm-Generated/1.json"
with urllib.request.urlopen(url, timeout=30) as response:
    public_bytes = response.read()
local_bytes = args.local.read_bytes()
proof = {"public_url": url, "commit": "f4d2b6da464a826580e59b3a0eae15ea2d642d7c",
         "public_sha256": hashlib.sha256(public_bytes).hexdigest(),
         "local_sha256": hashlib.sha256(local_bytes).hexdigest(),
         "byte_identical": public_bytes == local_bytes, "public_bytes": len(public_bytes),
         "network_request": "GET public URL only; no local content, credentials or labels transmitted"}
args.output.write_text(json.dumps(proof, indent=2), encoding="utf-8")
print(json.dumps(proof))
raise SystemExit(0 if proof["byte_identical"] else 2)
