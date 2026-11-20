"""Replay the complete original scheduler in each bank and seal its observable decision traces."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
from observe import observe

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = ROOT / "runs/who_reproduction_20261119_01"
KIT = Path(os.environ.get("COREX_WHO_KIT",PRIOR / "from_github")).resolve()
OUT = Path(os.environ.get("COREX_WHO_STABILITY_OUT",ROOT / "runs/who_review_stability_20261119_01")).resolve()
sys.path.insert(0,str(KIT))
from execution import inference_boundary, load, seal, sha
os.environ["CERI_ARCHIVE_ROOT"] = str(KIT / "source/ceri-research")
sys.path.insert(0,str(KIT / "source/corex-rsi/scripts"))
import deploy_who_terminal_rejection as deployed

STAGES = ("seed","native","owned","observed","delivery","binding","terminal")


def reject(*args):
    raise AssertionError("An observational replay attempted a new model request")


def capture(bank):
    previous = KIT / ("output/replay" if bank == "archive" else "output/fresh-replay")
    public, rows = load(KIT / "inputs/public.json"), load(KIT / "inputs/cohort.json")
    protocol = load(KIT / "inputs/protocol.json")
    observed = {}
    OUT.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=OUT) as temp:
        folder = Path(temp)
        for phase in protocol["phases"]:
            copyfile(previous / (phase+".sqlite"),folder / (phase+".sqlite"))
        with observe(deployed.study.a,observed), inference_boundary(KIT,KIT,"replay"):
            records, schedule = deployed.execute(rows,public,lambda _:reject,folder,protocol["phases"],protocol["work_identity"])
    old = load(previous / "predictions.json")
    assert schedule == load(previous / "schedule.json") and len(observed) == len(rows) == 184
    for r in old:
        c = r["case"]
        result = records[c]
        assert {k:v for k,v in r.items() if k != "case"} == result
        obs = observed[c]
        assert obs["charges"] == result["charges"]
        obs["stages"]["terminal"] = result["decision"]
        assert set(obs["stages"]) == set(STAGES)
        obs["citations"]["terminal"] = result["citation"]
    target = OUT / bank
    target.mkdir(exist_ok=True)
    pin = seal(target / "observations.json",observed)
    seal(target / "TRACE_FROZEN.json", dict(observations_sha256=pin,inputs=sha(KIT / "inputs/public.json"),
         frozen_predictions=sha(previous / "predictions.json"),frozen_schedule=sha(previous / "schedule.json"),
         observer=sha(HERE / "observe.py"),cases=len(rows),calls=sum(len(r["charges"]) for r in old),new_calls=0))
    print(bank,"matched every prediction, charge and schedule;",len(observed),"paths",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank",choices=("archive","fresh"))
    capture(p.parse_args().bank)
