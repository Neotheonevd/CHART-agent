"""Run bounded paired development experiments. Default: prepare only, no API call."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "upgrade_v2" / "runtime"))
from http_provider import HTTPConfig, HTTPDiagnosisProvider
from run_online_diagnosis import load_provider_dotenv
from corex_rsi.data import digest, whowhen_public, score_whowhen
from corex_rsi.engine import Session
from corex_rsi.tools import ReplayWorkflow


def freeze_sources(output, hashes):
    snapshot = output / "source_snapshot"
    for name, expected in hashes.items():
        source = ROOT / name
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError("Source changed during experiment preparation")
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    transport = ROOT.parent / "upgrade_v2" / "runtime"
    receipts = {}
    for name in ("http_provider.py", "corex_runtime.py", "run_online_diagnosis.py", "online_diagnosis.py"):
        source = transport / name
        target = snapshot / "shared_transport" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        receipts[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    (output / "source_snapshot_manifest.json").write_text(json.dumps({"implementation": hashes,
        "shared_transport": receipts, "credentials_copied": False}, indent=2), encoding="utf-8")


def summarize(result):
    probes = [e for e in result["log"] if e["type"] == "matched_probe"]
    u = [p for p in probes if p["meta"] and p["admitted"]]
    descendants = [e for e in result["log"] if e["type"] == "model" and e["role"] in {"improver", "meta_reflector"}
                   and e.get("new_u_actually_invoked")]
    chain = [p for p in probes if p.get("recursive_revision_validated")]
    replay = [o for o in result["workspace"]["evidence"] if o.get("kind") == "replay"]
    return {"case_id": result["case_id"], "arm": result["arm"], "status": result["status"],
            "calls": result["calls"], "decision": result["decision"],
            "policy_adoptions": len([p for p in probes if p["admitted"]]),
            "u_adoptions": len(u), "modified_u_live_invocations": len(descendants),
            "modified_u_generated_later_patch": sum(e.get("response", {}).get("patch") is not None and e.get("validation_status")=="passed" for e in descendants),
            "recursive_revision_adoptions": len(chain),
            "execution_qualified_u_adoptions": sum(p["branches"]["new"]["objective"]["loss_reduction"] >
                p["branches"]["old"]["objective"]["loss_reduction"] for p in u),
            "successful_replay_observed": any(o["success"] for o in replay),
            "scope": result["scope"], "admission_limit": result["admission_limit"]}


def aggregate(summaries, selected_natural_cases):
    """Failures, missing sessions and abstentions stay in the denominator."""
    value = {}
    for arm in ("fixed_u", "rsi"):
        rows = [s for s in summaries if s["arm"] == arm]
        scored = [s for s in rows if "score" in s]
        value[arm] = {"planned_natural_denominator": selected_natural_cases,
                      "completed_natural_sessions": len(scored),
                      "agent_correct": sum(s["score"]["agent_correct"] for s in scored),
                      "step_correct": sum(s["score"]["step_correct"] for s in scored),
                      "joint_correct": sum(s["score"]["joint_correct"] for s in scored),
                      "provider_calls": sum(s["actual_provider_calls"] for s in rows),
                      "tokens": sum(s["used_tokens"] for s in rows),
                      "u_adoptions": sum(s["u_adoptions"] for s in rows),
                      "recursive_revision_adoptions": sum(s["recursive_revision_adoptions"] for s in rows)}
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dotenv", type=Path)
    parser.add_argument("--whowhen", type=Path, help="Raw source file; labels only read by post-session scorer")
    parser.add_argument("--whowhen-dir", type=Path, help="Directory of raw sources; requires explicit --case-ids or --limit")
    parser.add_argument("--case-ids", help="Comma-separated source stems selected before execution")
    parser.add_argument("--limit", type=int, help="Deterministic sorted prefix size; required for directory without explicit IDs")
    parser.add_argument("--controlled", choices=["stale", "wrong_operation", "joint"])
    parser.add_argument("--tau2-root", type=Path, help="Optional local tau2 source and data; needs its existing Python environment")
    parser.add_argument("--tau2-task", default="[mobile_data_issue]airplane_mode_on|bad_network_preference[PERSONA:Hard]")
    parser.add_argument("--max-calls-per-arm", type=int, default=16)
    parser.add_argument("--max-rounds", type=int, default=2)
    parser.add_argument("--total-token-budget", type=int, default=400000)
    parser.add_argument("--max-output-tokens", type=int, default=3200)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--shared-start", action=argparse.BooleanOptionalAction, default=True,
                        help="Freeze one shared initial diagnosis before comparing policies")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if not args.whowhen and not args.whowhen_dir and not args.controlled and not args.tau2_root:
        parser.error("Select at least one case")
    if args.whowhen and args.whowhen_dir:
        parser.error("Use one source selection mode")
    if args.max_calls_per_arm <= 0 or args.max_rounds <= 0 or args.total_token_budget <= 0:
        parser.error("Positive bounded budgets required")
    cases = []
    paths = [args.whowhen] if args.whowhen else []
    if args.whowhen_dir:
        if args.case_ids:
            names = args.case_ids.split(",")
            if len(set(names)) != len(names) or any(not n or any(c in n for c in "/\\:") or n in {".", ".."} for n in names):
                parser.error("Invalid or duplicate case ID")
            paths = [args.whowhen_dir / (n + ".json") for n in names]
        elif args.limit and args.limit > 0:
            paths = sorted(args.whowhen_dir.glob("*.json"))[:args.limit]
        else:
            parser.error("Directory selection requires explicit case IDs or positive limit")
    for path in paths:
        cases.append((whowhen_public(path), None, path))
    if args.controlled:
        workflow = ReplayWorkflow(revision="latest" if args.controlled == "wrong_operation" else "stale",
                                  operation="add" if args.controlled == "stale" else "subtract")
        cases.append((workflow.case("controlled-" + args.controlled), workflow, None))
    if args.tau2_root:
        from corex_rsi.tau2_adapter import Tau2Recovery
        workflow = Tau2Recovery(args.tau2_root, args.tau2_task)
        cases.append((workflow.case(), workflow, None))
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {"protocol": "corex-full-loop-development-v2", "development_only": True,
                "reference_task_answer_visible_to_both_arms": True, "attribution_labels_visible": False,
                "arm_order": ["fixed_u", "rsi"], "case_selection": [c.case_id for c, _, _ in cases],
                "sources": [{"case_id": c.case_id, "public_hash": c.hash, "event_count": len(c.events),
                             "raw_sha256": hashlib.sha256(p.read_bytes()).hexdigest() if p else None}
                            for c, _, p in cases],
                "execution_adapters": [w.provenance for _, w, _ in cases if hasattr(w, "provenance")],
                "adapter_initialization_cost": {c.case_id: dict(w.stats) for c, w, _ in cases if hasattr(w, "stats")},
                "code_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(ROOT.rglob("*.py")) if "runs" not in p.parts},
                "budgets": {"calls_per_arm": args.max_calls_per_arm, "rounds_per_arm": args.max_rounds,
                            "all_calls_cap": args.max_calls_per_arm * 2 * len(cases),
                            "all_token_reservation_cap": args.total_token_budget,
                            "max_output_tokens_per_call": args.max_output_tokens},
                "comparison": "same initial state, previews, tools, model and per-arm upper budgets; U frozen only in fixed_u",
                "shared_initial_diagnosis": args.shared_start,
                "shared_cost": "Billed once globally; charged fully to each arm's logical call/token cost. Included inside each arm's call cap.",
                "incumbent": "Supported explanation retained on abstention if its premise versions remain supported and unchanged; genuine contradictory premise changes may retract it.",
                "primary_metrics": ["post-session Agent/Step/Joint", "actual replay loss", "total model usage"],
                "mechanism_metrics": ["U edits", "changed descendant proposals", "new U invoked live", "later edits validated"],
                "qualification": "Source-coverage admission is a proxy, not proof of RSI benefit. Historical 184-case scores not comparable.",
                "validation_corrections": "at most one explicit charged schema-correction request per role invocation; transport errors never automatically retried",
                "real_execution_enabled": args.execute}
    for case, _, _ in cases:
        (args.output / (case.case_id + ".public.json")).write_text(json.dumps(asdict(case), ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    freeze_sources(args.output, manifest["code_sha256"])
    if not args.execute:
        print(json.dumps({"status": "prepared_no_network", "cases": manifest["case_selection"], "budgets": manifest["budgets"]}))
        return 0
    if not args.dotenv:
        parser.error("Real execution requires --dotenv")
    values = load_provider_dotenv(args.dotenv)
    original = os.environ.get("DEEPSEEK_API_KEY")
    os.environ["DEEPSEEK_API_KEY"] = values["DEEPSEEK_API_KEY"]
    summaries = []
    shared = []
    try:
        provider = HTTPDiagnosisProvider(HTTPConfig(base_url=values["DEEPSEEK_API_BASE"], model=values["DEEPSEEK_MODEL"],
            dry_run=False, max_calls=manifest["budgets"]["all_calls_cap"], max_total_tokens=args.total_token_budget,
            max_output_tokens=args.max_output_tokens, timeout_seconds=args.timeout,
            journal_path=str(args.output / "provider_journal.json")))
        manifest["provider_model"] = provider.config.model
        (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        for case, workflow, raw_path in cases:
            warm_start, warm_calls, warm_tokens = None, 0, 0
            if args.shared_start:
                start_tokens = provider.used_tokens
                shared_tools_before = dict(workflow.stats) if hasattr(workflow, "stats") else None
                common = Session(case, provider, args.output / (case.case_id + "-common"), arm="fixed_u", workflow=workflow,
                                 max_calls=min(6, args.max_calls_per_arm), max_rounds=1)
                prepared = common.prepare()
                warm_calls, warm_tokens = common.calls, provider.used_tokens - start_tokens
                shared.append({"case_id": case.case_id, "status": common.status, "calls": warm_calls,
                               "tokens": warm_tokens, "checkpoint": common.workspace.hash})
                if shared_tools_before is not None:
                    shared[-1]["environment_cost"] = {k: workflow.stats[k] - shared_tools_before[k] for k in shared_tools_before}
                if not prepared or provider.blocked_unknown:
                    (args.output / "shared_preparation.json").write_text(json.dumps(shared, indent=2), encoding="utf-8")
                    continue
                warm_start = common.workspace
            for arm in manifest["arm_order"]:
                if provider.blocked_unknown:
                    break
                before_tokens, before_calls = provider.used_tokens, provider.calls
                before_tools = dict(workflow.stats) if hasattr(workflow, "stats") else None
                result = Session(case, provider, args.output / (case.case_id + "-" + arm), arm=arm,
                                 workflow=workflow, max_calls=args.max_calls_per_arm, max_rounds=args.max_rounds,
                                 warm_start=warm_start, warm_calls=warm_calls).run()
                summary = summarize(result)
                summary.update(actual_provider_calls=provider.calls - before_calls,
                               used_tokens=provider.used_tokens - before_tokens,
                               attributed_calls=provider.calls - before_calls + warm_calls,
                               attributed_tokens=provider.used_tokens - before_tokens + warm_tokens)
                if before_tools is not None:
                    summary["environment_cost"] = {k: workflow.stats[k] - before_tools[k] for k in before_tools}
                    summary["attributed_environment_cost"] = {k: summary["environment_cost"][k] +
                        (shared[-1].get("environment_cost", {}).get(k, 0) if args.shared_start else 0) +
                        manifest["adapter_initialization_cost"][case.case_id][k] for k in before_tools}
                # The provider has no handle to the scorer or raw attribution gold.
                # Score only after run() has permanently returned for this arm.
                if raw_path:
                    summary["score"] = score_whowhen(raw_path, result["decision"])
                summaries.append(summary)
                (args.output / "summary.json").write_text(json.dumps({"sessions": summaries,
                    "shared_preparation": shared,
                    "aggregate": aggregate(summaries, len(paths)),
                    "accounting": provider.accounting()}, ensure_ascii=False, indent=2), encoding="utf-8")
                print(json.dumps(summary, ensure_ascii=False), flush=True)
        (args.output / "summary.json").write_text(json.dumps({"sessions": summaries,
            "shared_preparation": shared, "aggregate": aggregate(summaries, len(paths)),
            "accounting": provider.accounting()}, ensure_ascii=False, indent=2), encoding="utf-8")
        return 2 if (provider.blocked_unknown or any(s["status"] == "error" for s in summaries)
                     or any(s["status"] == "error" for s in shared)) else 0
    finally:
        if original is None:
            os.environ.pop("DEEPSEEK_API_KEY", None)
        else:
            os.environ["DEEPSEEK_API_KEY"] = original


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}))
        raise SystemExit(2)
