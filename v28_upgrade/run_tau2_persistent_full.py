"""Run the persistent repair policy on the previously frozen 114 tasks."""

import argparse
import os
from pathlib import Path
import shutil

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import run_tau2_feedback_comparison as runner
from v28_rsi import tau2_persistent_repair as actor

live = runner.live
STUDIES = live.HERE / "studies"
OUT = STUDIES / "tau2_persistent_full114_20261115"
PREVIOUS = STUDIES / "tau2_directional_recovery_20261115"
STAGE1 = STUDIES / "tau2_persistent_checkpoint13_20261115"
STAGE2 = STUDIES / "tau2_persistent_new_failures_20261115"
ARMS = ("ceri_graph_a", "ceri_graph_ab", "ceri_graph_abc")


def prerequisites():
    small = live.read(STAGE1 / "RESULTS.json")
    if (small["n_paired_scored"] != 13 or small["success"]["learned"] != 13
            or small["quota_reads"]["learned"] >= small["quota_reads"]["fixed"]):
        raise RuntimeError("The first matched comparison failed its success and lookup gate")
    followup = live.read(STAGE2 / "RESULTS.json")
    if followup["n_paired_scored"] != len(live.read(STAGE2 / "PROTOCOL.json")["cases"]):
        raise RuntimeError("Held-out experiment does not have complete paired scores")


def prepare():
    prerequisites()
    if (OUT / "STARTED.json").exists():
        raise RuntimeError("Already started")
    old = live.read(PREVIOUS / "PROTOCOL.json")
    assert len(set(old["sample"])) == len(old["sample"]) == 114
    files = [Path(__file__), Path(runner.__file__), Path(actor.__file__),
             PREVIOUS / "PROTOCOL.json", PREVIOUS / "RESULTS.json",
             STAGE1 / "RESULTS.json", STAGE2 / "RESULTS.json",
             live.HERE / "v28_rsi/tau2_directional_learning.py",
             live.HERE / "v28_rsi/tau2_pre_escalation_check.py"]
    pins = {**old["pins"], **{str(path.resolve()): live.sha(path) for path in files}}
    snapshot = OUT / "SOURCE_SNAPSHOT"
    snapshot.mkdir(parents=True, exist_ok=True)
    for path, value in pins.items():
        source = Path(path)
        assert live.sha(source) == value
        if source.suffix == ".py":
            shutil.copy2(source, snapshot / f"{value[:12]}_{source.name}")
    protocol = dict(old, arms=list(ARMS), pins=pins,
                    scope="114 official Telecom tasks; three paired arms with the same app-name correction",
                    learning_resets="Identical empty experience at start; only earlier live public traces can update policy",
                    ablations={"ceri_graph_a": "fixed persistent repair actor",
                               "ceri_graph_ab": "fixed actor with bottom-layer experience",
                               "ceri_graph_abc": "bottom-layer experience plus graph-guided account evidence reuse"})
    live.durable_save(OUT / "PROTOCOL.json", protocol)
    print("Frozen 114 tasks with the previous seed and budget.", flush=True)


def run():
    prerequisites()
    runner.METHODS = runner.CERI = ARMS
    runner.execute(full=True, destination=OUT, revision=actor)
    completed = live.read(OUT / "RESULTS.json")
    previous = live.read(PREVIOUS / "RESULTS.json")
    current_arms = {arm: {r["index"]: r for r in completed["rows"] if r["arm"] == arm}
                    for arm in ARMS}
    old = {r["index"]: r for r in previous["rows"] if r["arm"] == ARMS[-1]}
    common = sorted(set.intersection(*(set(data) for data in current_arms.values())))
    valid = [i for i in common if all(data[i]["scored"] for data in current_arms.values())]
    historical = [i for i in valid if i in old and old[i]["scored"]]
    learned = current_arms[ARMS[-1]]
    reused = {}
    for i in common:
        experience = OUT / ARMS[-1] / f"{i:03d}" / "EXPERIENCE.json"
        if experience.exists():
            count = sum(s.get("decision") == "reuse_account_evidence" for s in live.read(experience)["steps"])
            if count:
                reused[i+1] = count
    live.durable_save(OUT / "PAIRED_PERSISTENT_AUDIT.json", {
        "common_slots": len(common), "common_scored": len(valid),
        "success": {a: sum(current_arms[a][i]["success"] for i in valid) for a in ARMS},
        "old_learning_common_scored": len(historical),
        "old_learning_success": sum(old[i]["success"] for i in historical),
        "new_learning_success": sum(learned[i]["success"] for i in historical),
        "learning_only": [i+1 for i in valid if learned[i]["success"]
                          and not current_arms[ARMS[1]][i]["success"]],
        "bottom_only": [i+1 for i in valid if current_arms[ARMS[1]][i]["success"]
                        and not learned[i]["success"]],
        "quota_reuse_per_case": reused,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "run"))
    {"prepare": prepare, "run": run}[parser.parse_args().phase]()
