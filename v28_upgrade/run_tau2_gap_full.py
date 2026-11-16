"""Chronological, empty-experience run of graph-gap RSI on Telecom 114."""

import argparse
import json
from pathlib import Path
import shutil

import run_tau2_feedback_comparison as replay
from v28_rsi import tau2_graph_gap_rsi as actor
from v28_rsi.tau2_graph_gap_rsi import PlannerExperience, final_feedback


live = replay.live
ROOT = live.HERE
BASELINE = ROOT / "studies" / "tau2_pending_blocker_full114_20261115"
PILOT = ROOT / "studies" / "tau2_graph_gap_pilot_20261116"
OUT = ROOT / "studies" / "tau2_graph_gap_full114_20261116"
ARM = "ceri_graph_abc"
MAX_CALLS = 5_000
MAX_TOKENS = 30_000_000
MAX_PEAK_NANOS = 8_000_000_000


def register(arms):
    from tau2.registry import registry

    def create(tools, domain_policy, llm, llm_args, **_):
        return actor.GapResidualAgent(tools=tools, domain_policy=domain_policy, llm=llm,
                                      llm_args=llm_args, profile=ARM)

    assert tuple(arms) == (ARM,)
    registry.register_agent_factory(create, ARM)


def prepare():
    from tau2.data_model.tasks import Task

    if (OUT / "PROTOCOL.json").exists():
        raise RuntimeError("Already frozen")
    prior = live.read(BASELINE / "PROTOCOL.json")
    assert len(set(prior["sample"])) == len(prior["sample"]) == 114
    assert live.CALLS_PER_ROLE == prior["calls_per_role_per_case"]
    assert live.TOKENS_PER_ROLE == prior["tokens_per_role_per_case"]
    tasks = {row["id"]: row for row in live.read(live.DATA / "tasks.json")}
    for key in prior["sample"]:
        Task.model_validate(tasks[key])
    register((ARM,))
    blank = PlannerExperience(ARM)
    assert not blank.carrier_validated and not blank.apn_validated and not blank.active_switches
    sources = [Path(__file__), Path(replay.__file__), Path(live.__file__), Path(actor.__file__),
               BASELINE / "PROTOCOL.json", BASELINE / "RESULTS.json", PILOT / "RESULTS.json",
               live.DATA / "tasks.json"]
    sources.extend((ROOT / "v28_rsi").glob("tau2_*.py"))
    pins = {str(path.resolve()): live.sha(path) for path in sources}
    snapshot = OUT / "SOURCE_SNAPSHOT"
    snapshot.mkdir(parents=True, exist_ok=True)
    for path in sources:
        if path.suffix == ".py":
            shutil.copy2(path, snapshot / path.name)
    protocol = dict(prior, pins=pins, arms=[ARM], batch_call_cap=MAX_CALLS, batch_token_cap=MAX_TOKENS,
                    peak_price_budget_usd=MAX_PEAK_NANOS / 1e9,
                    scope="Official Telecom 114, replay prior sample order and seed. One fresh candidate arm.",
                    seed_policy="Empty experience. Only earlier public trajectories in this run train the next task.",
                    comparisons="Frozen A+B and prior C. Historical paired comparison, no renewed baseline requests.")
    live.durable_save(OUT / "PROTOCOL.json", protocol)
    print("Preflight verified 114 official tasks, frozen comparison and empty initial experience.", flush=True)


def charge(usage):
    hit = usage.get("prompt_cache_hit_tokens",
                    (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    hit = min(usage["prompt_tokens"], max(0, hit or 0))
    miss = usage["prompt_tokens"] - hit
    return 6 * hit + 300 * miss + 1200 * usage["completion_tokens"]


class BudgetedTransport(live.Transport):
    """Aggregate admission plus the original per-role and unknown-request guards."""

    def __init__(self, raw):
        self.calls = self.tokens = self.peak_nanos = 0
        self.tape = OUT / "BATCH_USAGE.json"
        if self.tape.exists():
            totals = live.read(self.tape)
            self.calls = totals["calls"]
            self.tokens = totals["tokens_or_reserved"]
            self.peak_nanos = totals["peak_nanos"]
        super().__init__(self.wrap(raw))

    def save_totals(self):
        live.durable_save(self.tape, {"calls": self.calls, "tokens_or_reserved": self.tokens,
                                      "peak_nanos": self.peak_nanos})

    def __call__(self, **request):
        options = {**request, "num_retries": 0, "max_tokens": live.OUTPUT_CAP, "timeout": 55,
                   "temperature": 0, "api_base": live.BASE, "extra_body": {"thinking": {"type": "disabled"}}}
        size = len(json.dumps(options, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))
        reserve = size + live.OUTPUT_CAP + 1024
        cost = size * 300 + (live.OUTPUT_CAP + 1024) * 1200
        if (self.calls >= MAX_CALLS or self.tokens + reserve > MAX_TOKENS
                or self.peak_nanos + cost > MAX_PEAK_NANOS):
            self.stopped = True
            live.CURRENT.get()["problem"] = "aggregate_budget"
            raise RuntimeError("Frozen aggregate budget")
        return super().__call__(**request)

    def wrap(self, raw):
        def send(**request):
            size = len(json.dumps(request, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))
            reserve = size + live.OUTPUT_CAP + 1024
            cost = size * 300 + (live.OUTPUT_CAP + 1024) * 1200
            self.calls += 1
            self.tokens += reserve
            self.peak_nanos += cost
            self.save_totals()
            result = raw(**request)
            usage = result.usage.model_dump()
            priced = charge(usage)
            self.tokens += usage["total_tokens"] - reserve
            self.peak_nanos += priced - cost
            self.save_totals()
            return result
        return send


def comparable(row):
    return row["scored"] and row["termination"] not in {
        "aggregate_budget", "per_role_budget", "blocked_unknown_body", "unknown_model_request",
        "transport_stopped", "interrupted_dialogue", "infrastructure_error",
    }


def review():
    result = live.read(OUT / "RESULTS.json")
    previous = live.read(BASELINE / "RESULTS.json")
    candidate = {row["index"]: row for row in result["rows"]}
    summary = {}
    for baseline in ("ceri_graph_ab", "ceri_graph_abc"):
        old = {row["index"]: row for row in previous["rows"] if row["arm"] == baseline}
        assert all(row["task_id"] == old[index]["task_id"] for index, row in candidate.items())
        common = [i for i, row in candidate.items() if comparable(row) and comparable(old[i])]
        summary[baseline] = {
            "same_scored_cases": len(common),
            "old_success": sum(old[i]["success"] for i in common),
            "new_success": sum(candidate[i]["success"] for i in common),
            "gains": [i + 1 for i in common if candidate[i]["success"] and not old[i]["success"]],
            "losses": [i + 1 for i in common if old[i]["success"] and not candidate[i]["success"]],
        }
    triggered = {}
    for index in candidate:
        file = OUT / ARM / f"{index:03d}" / "EXPERIENCE.json"
        if file.exists():
            actions = [x for x in live.read(file)["steps"] if x.get("decision") == "apply_graph_gap"]
            if actions:
                triggered[str(index + 1)] = actions
    live.durable_save(OUT / "PAIRED.json", {"scheduled": 114, "attempted": len(candidate),
                      "passed": sum(row["success"] for row in candidate.values()),
                      "stopped": result["stopped"], "historical_pairs": summary,
                      "gap_events": triggered, "usage": live.read(OUT / "BATCH_USAGE.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "run", "resume", "review"))
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare()
    elif args.phase == "review":
        review()
    else:
        replay.METHODS = replay.CERI = (ARM,)
        live.Transport = BudgetedTransport
        import sys
        replay.execute(full=True, resume=args.phase == "resume", destination=OUT, revision=sys.modules[__name__])
        review()
