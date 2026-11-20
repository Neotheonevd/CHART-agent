"""Compare the frozen Retail controller with three same-opportunity reviews in native dialogues."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT_SCRIPTS = Path(os.environ.get("CERI_RETAIL_PARENT_SCRIPTS", HERE.parent / "retail_scope_20261119")).resolve()
PARENT = Path(os.environ.get("CERI_RETAIL_PARENT", ROOT / "runs/tau2_retail_scope114_20261119_01")).resolve()
OUT = Path(os.environ.get("CERI_RETAIL_ADDRESS_OUT", ROOT / "runs/tau2_retail_pending_address_20261120_01")).resolve()
sys.path[:0] = [str(HERE), str(PARENT_SCRIPTS)]
import study as native
from address_agent import ARMS, make_agent
from scope import train_transitions

store = native.store
GROUPS = {"archive_validation": "validation", "archive_A": "test_A", "archive_B": "test_B",
          "fresh_validation": "validation", "fresh_test": "test_A"}
DESIGN = ["104", "111"]
CODE = ("scope.py", "address_agent.py", "retail_trial.py", "test_scope.py")
PREFIX = "research_updates/20261120_retail_pending_address/"


def original_protocol():
    native.OUT = PARENT
    return native.plan()


def prepare():
    import test_scope
    tests = unittest.defaultTestLoader.loadTestsFromModule(test_scope)
    if not unittest.TextTestRunner(verbosity=1).run(tests).wasSuccessful():
        raise RuntimeError("Shipping-scope counterexamples failed")
    parent = original_protocol()
    assert store.sha(PARENT / "MEMORY.json") == store.read(PARENT / "MEMORY_FROZEN.json")["sha256"]
    sources = train_transitions(store.read(PARENT / "MEMORY.json"))
    assert len(sources) >= 2 and set(sources) <= set(parent["cohorts"]["fit"])
    origins = {name: store.sha(PARENT / group / "SEALED.json") for name, group in GROUPS.items() if name.startswith("archive")}
    cohort = {name: parent["cohorts"][group] for name, group in GROUPS.items()}
    p = dict(official=parent["official"], collaborator=parent["peer"], parent_protocol=store.sha(PARENT / "PROTOCOL.json"),
             parent_memory=store.sha(PARENT / "MEMORY.json"), source_seals=origins, training_tasks=sources, known_design=DESIGN,
             code={n: store.sha(HERE / n) for n in CODE}, data=parent["data"], native_adapter=parent["code"],
             cases=cohort, model=parent["model"], seed=parent["seed"], max_steps=parent["max_steps"],
             calls_per_role=parent["max_calls_per_role"], tokens_per_role=parent["max_tokens_per_role"], max_output=parent["max_output"],
             aggregate_per_arm_group=parent["aggregate"], arms=ARMS,
             task="Identify a shipping-address request that the customer already made for the same order, before a proposed one-time item change closes the policy window. A review can use only the conversation to date and original agent tools. Shipping details, order aliases, promises and permission must be grounded in that conversation. Do not anticipate a requirement first disclosed later.",
             design="Archive validation37 and two official test40 draws use the frozen collaborator's exact native SDK receipts until an actual divergence. Their continuations are conditional. Fresh validation37 and fresh test40 start from the original simulator and empty response banks. Draws share task definitions with earlier development; only model responses in the fresh groups are new. All arms use official ALL reward and identical role, token, step and aggregate ceilings. Missing or unresolved tasks stay in each scheduled denominator.",
             controls="Peer is the previously released verified controller. Neutral and both informed variants request a single revision at each eligible order's first trigger in an episode. Neutral mentions general official policy and consent. Policy adds the scoped shipping obligation, evidence-message indices and operation ordering. Experience adds the observed training transition; all other behavior is identical to policy. No arm forces the revision or supplies a desired address. The comparison with peer also counts extra review calls.",
             outcomes="Primary is native strict success for every scheduled case. For a success upgrade require experience >= peer in each of the five cohorts and a strict net advantage over both peer and neutral on the 77 newly sampled dialogues after excluding the two known design IDs. Require a separate strict advantage over policy before crediting the training addition with reward. Report first divergent decision, commitments, whether a shipping write succeeded before or after the item write, actual duplicate or extra questions, actual action counts and role usage. Report all known design cases separately, including cases that disclose the requirement after the item write. Binary reward differences use paired case comparisons. A corrected ordering without higher reward is a policy effect.",
             sharing="Only identical SDK calls with the same task, cohort, role and complete ancestry can share a physical result. The archive bank is seeded solely with the original peer's verified response path. Fresh cohorts start empty. The role, full request hash, parent, response bytes, actual token counts and provider identity hashes are validated; unresolved requests are never resent. Store conversation and raw responses locally and publish coordinates and hashes.")
    store.save(OUT / "PROTOCOL.json", p)
    store.save(OUT / "PROTOCOL_FROZEN.json", {"sha256": store.sha(OUT / "PROTOCOL.json")})
    native.retail_bank.setup_db(OUT)
    print("registered", {name: len(cases) for name, cases in cohort.items()}, "training tasks", len(sources), flush=True)


def plan(check_remote=False):
    p = store.read(OUT / "PROTOCOL.json")
    assert store.sha(OUT / "PROTOCOL.json") == store.read(OUT / "PROTOCOL_FROZEN.json")["sha256"]
    assert all(store.sha(HERE / n) == h for n, h in p["code"].items())
    assert store.sha(PARENT / "PROTOCOL.json") == p["parent_protocol"] and store.sha(PARENT / "MEMORY.json") == p["parent_memory"]
    if check_remote:
        data = (OUT / "PROTOCOL.json").read_bytes()
        expected = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        assert store.read(OUT / "GITHUB_protocol.json")["checked_blobs"][PREFIX + "PROTOCOL.json"] == expected
    return p


def initialize(group, offline):
    global GROUP, OFFLINE, SPEC
    GROUP, OFFLINE = group, offline
    SPEC = plan()
    parent = original_protocol()
    parent["cohorts"] = {**parent["cohorts"], group: SPEC["cases"][group]}
    native.initialize(parent, group, offline)
    native.OUT = OUT
    from tau2.registry import registry
    for mode in ARMS[1:]:
        def factory(tools, domain_policy, llm, llm_args, _arm=mode, **_):
            return make_agent(_arm, native.MEM, tools, domain_policy, llm, llm_args)
        # The scoped predecessor already had a "neutral" factory. Our controller uses independent registry names.
        registry.register_agent_factory(factory, "retail_scope_address_" + mode)


def archive_bank(case):
    source_group = GROUPS[GROUP]
    sealed = PARENT / source_group / "SEALED.json"
    assert store.sha(sealed) == SPEC["source_seals"][GROUP]
    directory = PARENT / source_group / "cases" / case
    target = OUT / GROUP / "cases" / case / "bank"
    assert store.sha(directory / "peer/RESULT.json") == store.read(sealed)["cases"][case + "/peer"]
    assert store.sha(directory / "peer/CALLS.json") == store.read(directory / "peer/RESULT.json")["calls_sha256"]
    raw = store.read(directory / "peer/CALLS.json")
    chain = "root"
    for call in raw:
        assert call["parent"] == chain and call["slot"] == native.evidence.digest([chain, call["role"], call["request"]])
        src, dest = directory / "bank" / call["slot"], target / call["slot"]
        assert store.sha(src / "response.json") == call["response"]
        if not OFFLINE:
            dest.mkdir(parents=True, exist_ok=True)
        for name in ("request.json", "response.json", "DISPATCH.json"):
            if not (dest / name).is_file() and not OFFLINE:
                shutil.copyfile(src / name, dest / name)
            assert store.sha(dest / name) == store.sha(src / name)
        chain = native.evidence.digest([call["slot"], call["response"]])


def arm_name(mode):
    return "peer" if mode == "peer" else "address_" + mode


def simulate(case):
    archived = GROUP.startswith("archive")
    if archived:
        archive_bank(case)
    folder = OUT / GROUP / "cases" / case
    with TemporaryDirectory(dir=OUT) as scratch:
        order = ["peer", *sorted(ARMS[1:], key=lambda a: native.evidence.digest([GROUP, case, a]))]
        for mode in order:
            arm = arm_name(mode)
            record = folder / arm / "RESULT.json"
            missing = record.with_name("UNAVAILABLE.json")
            if missing.is_file():
                assert not record.exists()
                continue
            if not (record.exists() and not OFFLINE):
                try:
                    native.episode(native.TASKS[case], arm, Path(scratch))
                except RuntimeError:
                    # Retain infrastructure-terminated episodes for the scheduled denominator; a code fault propagates.
                    ledger = folder / arm / "API_LEDGER.json"
                    unknown = [r for r in store.read(ledger)["receipts"] if r.get("status") in ("UNKNOWN", "IN_FLIGHT")] if ledger.exists() else []
                    physical = sorted(d.name for d in (folder / "bank").glob("*") if (d / "DISPATCH.json").is_file() and not (d / "response.json").is_file())
                    if OFFLINE or not unknown or not physical:
                        raise
                    store.save(missing, dict(reason="unresolved_provider_request", slots=physical, ledger=store.sha(ledger)))
                    continue
            r = store.read(record)
            assert r["conversation_sha256"] == store.sha(record.with_name("MESSAGES.json"))
            assert r["calls_sha256"] == store.sha(record.with_name("CALLS.json"))
            if archived and mode == "peer":
                original = PARENT / GROUPS[GROUP] / "cases" / case / "peer"
                for n in ("RESULT.json", "MESSAGES.json", "ACTIONS.json", "CALLS.json", "GRADE.json"):
                    assert store.sha(original / n) == store.sha(record.with_name(n)), (GROUP, case, n)
    return case


def execute(group, offline, workers):
    p = plan(check_remote=not offline)
    cases = p["cases"][group]
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(group, offline)) as pool:
        futures = [pool.submit(simulate, case) for case in cases]
        for n, future in enumerate(as_completed(futures), 1):
            future.result()
            if n == 1 or n % 10 == 0 or n == len(cases):
                print(group, "offline" if offline else "native", n, "/", len(cases), flush=True)
    files = {}
    for case in cases:
        for mode in ARMS:
            path = OUT / group / "cases" / case / arm_name(mode) / "RESULT.json"
            if not path.is_file():
                path = path.with_name("UNAVAILABLE.json")
            files[case + "/" + mode] = {"file": path.name, "sha256": store.sha(path)}
    manifest = dict(protocol=store.sha(OUT / "PROTOCOL.json"), cases=files)
    if offline:
        assert manifest == store.read(OUT / group / "SEALED.json")
    store.save(OUT / group / ("REPLAYED.json" if offline else "SEALED.json"), manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "live", "replay"))
    parser.add_argument("--groups", nargs="+", choices=tuple(GROUPS), default=list(GROUPS))
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=7)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        for group in args.groups:
            execute(group, args.action == "replay", args.workers)
