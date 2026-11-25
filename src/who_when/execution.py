"""Shared inference entry for an original wire bank or an independent DeepSeek run."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(path, value):
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if path.exists() and raw != path.read_bytes():
        raise ValueError(f"Existing output differs: {path.name}")
    if not path.exists():
        pending = path.with_suffix(path.suffix + ".pending")
        pending.write_bytes(raw)
        os.replace(pending, path)
    return hashlib.sha256(raw).hexdigest()


@contextmanager
def inference_boundary(kit, evidence, mode):
    active = [True]
    forbidden = [kit / "scoring", kit / "expected", kit / "historical", evidence / "expected", evidence / "historical"]
    def guard(event, args):
        if not active[0]:
            return
        if mode == "replay" and event in {"socket.connect", "socket.getaddrinfo"}:
            raise RuntimeError("Offline replay attempted to use the network")
        if event == "open" and isinstance(args[0], (str,bytes,os.PathLike)):
            # Historical wire bytes are loaded by the transport before opening this scope.
            p = Path(os.fsdecode(args[0]))
            if any(p.is_relative_to(f) for f in forbidden) or p.name.startswith(".env"):
                raise PermissionError("Inference attempted to open a scoring, archive, or credential file")
    sys.addaudithook(guard)
    try:
        yield
    finally:
        active[0] = False


def run(kit, source, folder, mode, evidence=None):
    kit, source, folder = map(lambda p:Path(p).resolve(), (kit,source,folder))
    evidence = Path(evidence).resolve() if evidence else kit
    folder.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(source / "scripts"))
    import deploy_who_terminal_rejection as deployed
    protocol = load(kit / "inputs/protocol.json")
    if sha(kit / "inputs/cohort.json") != protocol["cohort_sha256"] or sha(kit / "inputs/public.json") != protocol["public_sha256"]:
        raise ValueError("Public inputs have changed")
    rows, publics = load(kit / "inputs/cohort.json"), load(kit / "inputs/public.json")
    engine = deployed.study.a
    if any(set(p) != {"question","reference_task_answer","history"} for p in publics.values()):
        raise ValueError("Unexpected model input fields")
    if mode not in {"replay", "live"}:
        raise ValueError("Unknown execution mode")
    if mode == "live" and not os.environ.get("DEEPSEEK_API_KEY"):
        raise ValueError("Set DEEPSEEK_API_KEY to run a new live evaluation")
    binding = dict(mode=mode, protocol=sha(kit / "inputs/protocol.json"),
                   entry=sha(source / "scripts/deploy_who_terminal_rejection.py"))
    bank = {}
    if mode == "replay":
        ledger_file = evidence / "historical/receipts.json"
        binding["receipts_sha256"] = sha(ledger_file)
        for record in load(ledger_file):
            body = (evidence / "historical/responses" / (record["response"] + ".json")).read_bytes()
            request = (evidence / "historical/requests" / (record["request"] + ".json")).read_bytes()
            if hashlib.sha256(body).hexdigest() != record["response"] or hashlib.sha256(request).hexdigest() != record["request"]:
                raise ValueError("Original request or return differs from its digest")
            slot = (record["case"], record["ordinal"], record["request"])
            provider = json.loads(body)
            if slot in bank or provider["id"] != record["response_id"] or provider["model"] != record["response_model"] or provider["usage"] != record["usage"] or record["tokens"] != provider["usage"]["total_tokens"]:
                raise ValueError("Duplicate slot or provider receipt mismatch")
            bank[slot] = (body, request)
    seal(folder / "RUN_BINDING.json", binding)
    calls = 0
    def for_case(case):
        audited = None
        if mode == "live":
            audited = engine.e.durable.AuditedExchange(folder / "journals" / case, engine.e.http_library())
        def exchange(ordinal, req):
            nonlocal calls
            if mode == "replay":
                raw, original = bank[case, ordinal, req.key]
                if engine.e.core.canonical(req.body).encode("utf-8") != original:
                    raise ValueError("Rebuilt request differs from the archived request")
            else:
                raw = audited(ordinal, req)
            calls += 1
            if calls == 1 or calls % 25 == 0:
                print(mode, calls, "exchanges", flush=True)
            return raw
        return exchange
    with inference_boundary(kit, evidence, mode):
        results, schedule = deployed.execute(rows, publics, for_case, folder, protocol["phases"], protocol["work_identity"])
    ordered = [dict(case=r["case"], **results[r["case"]]) for r in rows]
    pins = dict(predictions=seal(folder / "predictions.json", ordered), schedule=seal(folder / "schedule.json", schedule))
    seal(folder / "SEALED.json", pins)
    print("Sealed", len(ordered), "predictions;", sum(len(r["charges"]) for r in ordered), "logical calls", flush=True)
