"""Prepare the exact public Who&When input used by the frozen protocol."""

import argparse
import hashlib
import json
from pathlib import Path


KIT = Path(__file__).resolve().parents[1] / "src/who_when"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Upstream checkout or flattened trajectory directory")
    args = parser.parse_args()
    indexed = {}
    for path in sorted(args.source.rglob("*.json")):
        if path.parent.name in {"Algorithm-Generated", "Hand-Crafted"}:
            name = f"{path.parent.name}-{path.name}"
        else:
            name = path.name
        if name.startswith(("Algorithm-Generated-", "Hand-Crafted-")):
            indexed.setdefault(name, []).append(path)

    data = {}
    for entry in json.loads((KIT / "inputs/cohort.json").read_bytes()):
        case, group = entry["case"], entry["group"]
        candidates = indexed.get(f"{case}.json", [])
        if len(candidates) != 1:
            parser.error(f"Expected one upstream file for {case}; found {len(candidates)}")
        row = json.loads(candidates[0].read_bytes())
        speaker = "role" if group == "Hand-Crafted" else "name"
        events = [{speaker: item.get(speaker) or item.get("role") or "Unknown Agent",
                   "content": str(item["content"])} for item in row["history"]]
        data[case] = {"question": row["question"], "reference_task_answer": row["ground_truth"], "history": events}

    encoded = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    expected = json.loads((KIT / "inputs/protocol.json").read_bytes())["public_sha256"]
    if hashlib.sha256(encoded).hexdigest() != expected:
        parser.error("The prepared data do not match the pinned upstream revision")
    output = KIT / "inputs/public.json"
    if output.exists() and output.read_bytes() != encoded:
        parser.error(f"An existing file at {output} contains different data")
    output.write_bytes(encoded)
    print(f"Prepared {len(data)} Who&When trajectories matching the frozen input SHA-256.")


if __name__ == "__main__":
    main()
