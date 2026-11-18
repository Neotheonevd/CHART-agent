"""Reconstruct the original outcome, proposal, factual Reader and direct judge byte for byte."""
import ast
import copy
import importlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("graph_competition_previous", HERE.parent / "who_independent_nomination_20261118/study.py")
N = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = N
spec.loader.exec_module(N)
B, native, load, save, sha = N.B, N.native, N.load, N.save, N.sha
OLD = B.ARCHIVE / "runs/who_strong_reference_v2_full184_20261116_01"
SRC = B.ARCHIVE / "src"
METHOD = SRC / "who_flow_graph_v2_20261116"
STRUCT = SRC / "who_structured_20261116"
rule = importlib.import_module(N.rules_pkg.__name__ + ".responsibility_graph")
pair_read = importlib.import_module(N.rules_pkg.__name__ + ".paired_responsibility_read")
OUT = B.PROJECT / "runs/who_graph_competition184_20261118_01"
CAPS = {"outcome": 1536, "proposal": 2048, "reader": 4096, "direct_recheck": 1536}


def original_functions(parser):
    path = METHOD / "method_v2.py"
    constants = {"OUTCOME", "PROPOSE", "READER", "FINAL", "DIRECT_FINAL"}
    env = dict(upstream=native.flow, json=json, re=re, copy=copy, original_parser=parser)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in constants:
            env[node.targets[0].id] = ast.literal_eval(node.value)
    assert constants <= env.keys()
    N.committed_functions(STRUCT / "run_structured.py", ["parse_answer"], env)
    N.committed_functions(path, ["request", "candidate", "bind", "outcome", "window", "scope", "facts", "final_payload", "decide"], env)
    N.committed_functions(METHOD / "run_v2.py", ["context", "history_payload", "proposal_payload"], env)
    transport = STRUCT / "structured_transport.py"
    all_nodes = ast.parse(transport.read_text(encoding="utf-8")).body
    provider = next(n for n in all_nodes if isinstance(n, ast.ClassDef) and n.name == "HTTPDiagnosisProvider")
    prepare = next(n for n in provider.body if isinstance(n, ast.FunctionDef) and n.name == "prepare")
    env["canonical"] = native.canonical
    exec(compile(ast.Module(body=[prepare], type_ignores=[]), str(transport), "exec"), env)
    return SimpleNamespace(**{k: v for k, v in env.items() if not k.startswith("__")})


def protocol_pins():
    p = load(OLD / "PROTOCOL.json")
    assert native.digest(p) == load(OLD / "PROTOCOL_FROZEN.json")["sha256"]
    assert p["n"] == 184 and p["model"] == "deepseek-flash" and p["temperature"] == "omitted"
    assert p["cohort_sha256"] == sha(OLD / "COHORT.json") and sha(OLD / "CACHE_MANIFEST.json") == p["cache_manifest_sha256"]
    assert load(OLD / "FINAL_STATE.json") == dict(aborted=False, attempted=184, scheduled=184)
    for file, pin in p["code"].items():
        assert sha(Path(file)) == pin, file
    return {n: sha(OLD / n) for n in ("PROTOCOL.json", "PROTOCOL_FROZEN.json", "COHORT.json", "PREDICTIONS_FROZEN.json", "CACHE_MANIFEST.json")}


class AdmissionStopped(Exception):
    def __init__(self, charges, stage, reservation):
        self.charges = charges.copy()
        self.stage = stage
        self.reservation = reservation


class Archive:
    def __init__(self):
        self.seeds = B.Archive()
        self.indexed = N.PlainArchive("indexed")
        self.api = original_functions(self.indexed.functions["original_parser"])
        self.rows = {r["case"]: r for r in load(OLD / "COHORT.json")}
        self.original = None

    def prepare(self, stage, request):
        cfg = SimpleNamespace(model="deepseek-flash", max_output_tokens=CAPS[stage], response_mode="json_object",
                              omit_temperature=True, deepseek_thinking_disabled=True)
        return self.api.prepare(SimpleNamespace(config=cfg), request)

    def physical(self, stage, request, journal):
        journal = journal.resolve()
        assert journal.is_relative_to(B.ARCHIVE / "runs") or journal.is_relative_to(B.PROJECT / "runs")
        body, reserve = self.prepare(stage, request)
        key = native.digest(body)
        assert (body, reserve) == self.prepare(stage, load(journal.parent/"REQUEST.json"))
        ledger = load(journal)
        receipt, = ledger["receipts"]
        assert receipt["status"] == "COMPLETE" and not receipt.get("automatic_retry") and not receipt.get("budget_overrun")
        assert ledger["calls"] == 1 and not ledger["unknown_reserved_tokens"] and not ledger.get("blocked_unknown")
        assert receipt["request_hash"] == key and receipt["reserved_tokens"] == reserve
        wirefile = journal.parent / receipt["wire_response_file"]
        assert wirefile.resolve().is_relative_to(journal.parent) and sha(wirefile) == receipt["response_sha256"]
        wire = load(wirefile)
        assert receipt["response_id"] == wire["id"] and receipt["response_model"] == wire["model"] == "deepseek-flash"
        tokens = ledger["used_tokens"]
        assert wire["usage"] == receipt["usage"] and 0 < tokens == wire["usage"]["total_tokens"] <= reserve
        try:
            raw = json.loads(wire["choices"][0]["message"]["content"])
        except (TypeError, json.JSONDecodeError):
            raw = None
        if isinstance(raw, dict):
            assert raw == load(journal.parent/"RESULT.json") and native.digest(raw) == receipt["parsed_response_hash"]
        else:
            assert receipt.get("output_valid") is False and not (journal.parent/"RESULT.json").exists()
            raw = {}
        return raw, dict(stage=stage, request=key, response=receipt["response_sha256"], reserve=reserve, tokens=tokens)

    def reply(self, folder, stage, request):
        saved = folder / stage
        assert load(saved/"REQUEST.json") == request
        note = load(saved/"CACHE.json") if (saved/"CACHE.json").exists() else None
        journal = Path(note["source"]) if note else saved/"api.json"
        raw, charge = self.physical(stage, request, journal)
        if note:
            assert note["request_hash"] == charge["request"] and note["wire_sha256"] == charge["response"]
            assert note["logical_tokens"] == charge["tokens"]
        if (saved/"RESULT.json").exists():
            assert raw == load(saved/"RESULT.json")
        else:
            assert (not raw and (note and note["completed_invalid"] or (saved/"ERROR.json").exists()))
        return raw, charge

    def source(self, row):
        public, seed, cost = self.seeds.seed(row)
        cid, original = row["case"], self.rows[row["case"]]
        folder = OLD / cid
        for key, path, value in (("public_sha256", "PUBLIC.json", public), ("seed_sha256", "SEED.json", seed)):
            assert sha(folder/path) == original[key] and load(folder/path) == value
        a = self.api
        req = a.request(a.OUTCOME, a.history_payload(public))
        assert sha(folder/"OUTCOME_REQUEST.json") == original["outcome_request_sha256"]
        assert req == load(folder/"OUTCOME_REQUEST.json")
        return folder, public, seed, cost, req

    def reader_request(self, public, packet):
        model_payload = {k: packet[k] for k in ("candidates", "fixed_failure", "outcome_node", "test", "sources")}
        return self.api.request(self.api.READER, {**self.api.context(public), **model_payload})

    def graph_inputs(self, row, capped=False):
        a = self.api
        folder, public, seed, fee, req = self.source(row)
        charges = []

        def ask(stage, request):
            _, reserve = self.prepare(stage, request)
            if capped and not N.fits(charges, reserve):
                raise AdmissionStopped(charges, stage, reserve)
            value, charge = self.reply(folder, stage, request)
            charges.append(charge)
            return value

        if capped and row["invalid_frozen_seed"]:
            raise AdmissionStopped(charges, "invalid_seed", None)
        observed = ask("outcome", req)
        fixed = a.outcome(public, observed)
        assert fixed == load(folder/"OUTCOME_FROZEN.json")
        proposed = ask("proposal", a.request(a.PROPOSE, a.proposal_payload(public, fixed, seed)))
        packet = a.scope(public, seed, fixed, proposed)
        assert packet == load(folder/"SCOPE_FROZEN.json")
        verify_windows(public, packet)
        raw = ask("reader", self.reader_request(public, packet))
        flat, old_graph = a.facts(packet, raw)
        assert flat == load(folder/"FLAT_FACTS.json") and old_graph == load(folder/"VERIFIED_GRAPH.json")
        return folder, public, seed, fee, fixed, packet, raw, flat, old_graph, charges

    def final(self, row, folder, public, seed, packet, flat, old_graph):
        a = self.api
        if self.original is None:
            sealed = load(OLD / "PREDICTIONS_FROZEN.json")
            assert native.digest(sealed["predictions"]) == sealed["sha256"]
            self.original = {r["case"]: r for r in sealed["predictions"]}
        payload = {**a.context(public), **a.final_payload(packet, flat, old_graph, "direct_recheck")}
        raw, fee = self.reply(folder, "direct_recheck", a.request(a.FINAL + "\n" + a.DIRECT_FINAL, payload))
        pred = dict(case=row["case"], **a.decide(packet, flat, old_graph, raw, "direct_recheck", seed, row["filename"]))
        assert pred == load(folder/"PREDICTION.json") == self.original[row["case"]]
        return pred, fee


def verify_windows(public, packet):
    for s in packet["sources"].values():
        event = public["history"][s["step"]]
        start = s["offset"]
        assert s["speaker"] == event.get("name", event.get("role", "Unknown Agent"))
        assert 0 <= start and len(s["text"]) <= 1800
        assert s["text"] == event["content"][start:start+len(s["text"])]
        assert s["original_chars"] == len(event["content"])
