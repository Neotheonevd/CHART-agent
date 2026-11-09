"""Prepare or explicitly execute one bounded within-case diagnostic RSI run."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

try:
    from .online_diagnosis import DiagnosisSession, PublicCase
    from .http_provider import HTTPConfig, HTTPDiagnosisProvider
except ImportError:
    from online_diagnosis import DiagnosisSession, PublicCase
    from http_provider import HTTPConfig, HTTPDiagnosisProvider


def load_provider_dotenv(path: Path) -> dict:
    """Read only three documented keys, no evaluation, subprocesses or printing."""
    allowed = {"DEEPSEEK_API_KEY", "DEEPSEEK_API_BASE", "DEEPSEEK_MODEL"}
    values = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name, value = name.strip(), value.strip()
        if name.startswith("export "):
            name = name[7:].strip()
        if name not in allowed:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if not value:
            raise ValueError("Provider dotenv contains an empty required value")
        values[name] = value
    if not allowed <= set(values):
        raise ValueError("Provider dotenv is missing one of the three required keys")
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dotenv", type=Path)
    parser.add_argument("--execute", action="store_true", help="Opt in to actual network calls; requires explicit budgets")
    parser.add_argument("--max-calls", type=int, default=0)
    parser.add_argument("--total-token-budget", type=int, default=0)
    parser.add_argument("--max-output-tokens", type=int, default=1024)
    parser.add_argument("--max-rounds", type=int, default=2)
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--timeout", type=int, default=45)
    args = parser.parse_args(argv)
    values = load_provider_dotenv(args.dotenv) if args.dotenv else {}
    case_value = json.loads(args.case.read_text(encoding="utf-8-sig"))
    # Provenance metadata stays local; only the three public fields are sent.
    case = PublicCase.from_dict({key: case_value[key] for key in ("case_id", "task", "source_windows")})
    args.output.mkdir(parents=True, exist_ok=True)
    original_key = os.environ.get(args.api_key_env)
    if args.execute and values:
        os.environ[args.api_key_env] = values["DEEPSEEK_API_KEY"]
    config = HTTPConfig(base_url=args.base_url or values.get("DEEPSEEK_API_BASE", "https://api.deepseek.com"),
                        model=args.model or values.get("DEEPSEEK_MODEL", "deepseek-flash"),
                        api_key_env=args.api_key_env, dry_run=not args.execute,
                        max_calls=args.max_calls, max_total_tokens=args.total_token_budget,
                        max_output_tokens=args.max_output_tokens, timeout_seconds=args.timeout,
                        journal_path=str(args.output / "provider_journal.json"))
    try:
        provider = HTTPDiagnosisProvider(config)
        session = DiagnosisSession(case, provider, max_rounds=args.max_rounds)
        result = session.run()
        result["input_provenance"] = {"source_case_path": str(args.case.resolve()),
                                      "metadata_not_sent": case_value.get("metadata"),
                                      "real_execution_enabled": args.execute,
                                      "provider_attempts": provider.calls,
                                      "comparison_to_legacy_76_73": "not_comparable_new_public_input_protocol"}
        (args.output / "session.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.output / "provider_accounting.json").write_text(json.dumps(provider.accounting(), ensure_ascii=False, indent=2), encoding="utf-8")
        summary = {key: result[key] for key in ("case_id", "provider_kind", "generation",
                  "same_case_U_self_modification_adopted", "modified_U_in_subsequent_main_request",
                  "conditional_U_behavior_effect_observed", "within_case_recursive_process_executed",
                  "modified_U_generated_subsequent_policy_update", "modified_U_adopted_subsequent_policy_update",
                  "within_case_recursive_update_chain_adopted", "attribution_decision", "unresolved",
                  "policy_semantics_audit_required",
                  "recursive_improvement_demonstrated")}
        summary.update(dry_run=not args.execute, calls=provider.calls,
                       used_tokens=provider.used_tokens, unknown_reserved_tokens=provider.unknown_reserved_tokens,
                       planned_provider_request_hash=provider.receipts[0]["request_hash"] if provider.receipts else None,
                       planned_model_content_hash=result["requests"][0]["model_content_hash"] if result["requests"] else None,
                       last_status=result["records"][-1]["status"] if result["records"] else "no_rounds",
                       output=str(args.output.resolve()))
        if result["requests"]:
            (args.output / "request_preview.json").write_text(json.dumps(result["requests"][0], ensure_ascii=False, indent=2), encoding="utf-8")
        (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if not args.execute or all(r["status"] != "stopped_or_rejected" for r in result["records"]) else 2
    finally:
        if args.execute and values:
            if original_key is None:
                os.environ.pop(args.api_key_env, None)
            else:
                os.environ[args.api_key_env] = original_key


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        # Configuration or filesystem exceptions can contain endpoint values;
        # emit type only, never a secret-bearing exception string.
        print(json.dumps({"status": "configuration_or_execution_failed", "error_type": type(exc).__name__}))
        raise SystemExit(2)
