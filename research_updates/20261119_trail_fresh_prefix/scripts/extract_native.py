"""Extract the pinned collaborator's inference functions with no machine-specific CLI."""
import argparse
import ast
import hashlib
from pathlib import Path


SOURCES = {
    "v28_rsi/core.py": ("97f697b7c6717603d7d69070552c2ffaf4be6a93", "canonical digest FORBIDDEN_GOLD reject_gold"),
    "v28_rsi/benchmarks.py": ("d251d4cdd9b4a7b2797e45dc3f5a737704bac77d", "trail_public"),
    "v28_rsi/trail_native.py": ("c6c57c9f412c1377bc19ecbb7cc5385da225257e", "CATEGORIES native_events validate_native_output"),
    "v28_rsi/trail_relations.py": ("41447b28fc7dbea7b3f2f9481427d5984afc640f", "ARTIFACT trace_structure relation_edges"),
    "run_trail_framework_pilot.py": ("d2433f5281bd7205e57b243182ca65a13830a478", "FINAL CALIBRATION ask span_windows"),
    "run_three_capability_trial.py": ("a170184a61de09cc0868ffbc8a6e7d1bdaa882b3", "Model"),
    "run_trail_role_full.py": ("31dbbba2d10390a239ec331c4ca64a2c8066a65f",
        "CASE_TOKENS READ_SLOTS MAX_PAIRED_TESTS BLOCK MAX_RECORDS MAX_REQUESTS MODES EDGE_TYPES SIGNAL "
        "RELATION LOCAL RELATION_ADDENDUM COMPARE RESOLVE FIND_MISSED PAIR_COMPARE ADD_ONLY "
        "catalog_for entries pack_candidates semantic_edges read_original reader native update_draft local_floor case_run"),
}

HEADER = '''"""Inference definitions from Neotheonevd/corex-rsi, commit 3166604ac0eaee0b6456e4a378c4aa02a7987c62."""
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from indexed_portable import read, save
from transport import HTTPConfig as BaseConfig, HTTPDiagnosisProvider

@dataclass(frozen=True)
class HTTPConfig(BaseConfig):
    response_mode: str = "json_object"

# The upstream full arm is evaluated. Its separately appended local-control sibling never feeds it.
ARMS = ("full",)
'''


def git_blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def extract(repo):
    blocks = [HEADER]
    for name, (expected, selected) in SOURCES.items():
        data = (repo / "v28_upgrade" / name).read_bytes()
        if git_blob(data) != expected:
            data = data.replace(b"\r\n", b"\n")
        assert git_blob(data) == expected, name
        source = data.decode("utf8")
        lines = source.splitlines()
        missing = set(selected.split())
        for node in ast.parse(source).body:
            targets = [node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else (
                [t.id for t in node.targets if isinstance(t, ast.Name)] if isinstance(node, ast.Assign) else [])
            names = missing.intersection(targets)
            if names:
                blocks.append("\n".join(lines[node.lineno-1:node.end_lineno]))
                missing -= names
        assert not missing, (name, missing)
    return ("\n\n\n".join(blocks) + "\n").encode("utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corex", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.write_bytes(extract(args.corex))
