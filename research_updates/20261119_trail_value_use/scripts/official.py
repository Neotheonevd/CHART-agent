"""Confirm every trace and aggregate with the fixed official TRAIL scoring code."""
import argparse
import hashlib
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import f1_score

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import trial
from trial import read,save,sha


def verify(a):
    p,base,tax,_=trial.setup(a.kit,a.parent,a.reader)
    from evaluate import label_at
    from location_protocol import mapped_pairs
    from score_choices import geometry
    assert all(sha(a.kit/n)==h for n,h in read(a.kit/"FROZEN.json").items())
    manifest=read(a.parent/"SCORING_INPUTS.json")
    ref=manifest["official_scorer_blob"]
    assert ref=="4289a1b192996b9c7fe4573db1ae27d5f78a7047"
    raw=a.scorer.read_bytes().replace(b"\r\n",b"\n")
    assert any(hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==ref for b in (raw,raw.rstrip(b"\n")+b"\n"))
    spec=importlib.util.spec_from_file_location("official_trail",a.scorer)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    pred=read(a.kit/"PREDICTIONS.json");scores=read(a.kit/"SCORES.json");cases=read(a.kit/"CASES.json");computed={}
    groups={"all":p["cases"],**p["folds"],"outside_design_101":[c for c in p["cases"] if c not in p["folds"]["design"]],
            "official_unpatched_116":[r["case"] for r in base["cases"] if r["reference_case"]!=manifest["syntax_repair"]["case"]]}
    aggregate_count=0
    for row in base["cases"]:
        c=row["case"];data,_=label_at(a.labels,c,manifest)
        ev=trial.front.events_for(a.traces,row); geom=geometry(ev)
        for draw in p["draws"]:
            for arm,coords in pred[draw][c].items():
                for view,values in (("native",coords),("mapped",mapped_pairs(coords,geom,ev)[0])):
                    y=module.calculate_metrics(data,{"errors":[dict(location=x,category=k) for x,k in values]},tax["categories"])
                    r=cases[c]["views"][view][draw][arm]
                    assert math.isclose(r["joint"],y["joint_accuracy"],abs_tol=1e-12) and math.isclose(r["location"],y["location_accuracy"],abs_tol=1e-12)
                    computed[c,view,draw,arm]=y
    for view,cohorts in scores["tables"].items():
        for group,draws in cohorts.items():
            for d,methods in draws.items():
                for arm,report in methods.items():
                    vals=[computed[c,view,d,arm] for c in groups[group]]
                    for key,official in (("location_category_joint","joint_accuracy"),("location_accuracy","location_accuracy")):
                        assert math.isclose(report[key],np.mean([v[official] for v in vals]),abs_tol=1e-12)
                    f1=f1_score([r["y_true"] for r in vals],[r["y_pred"] for r in vals],average="weighted",zero_division=0)
                    assert math.isclose(report["weighted_category_f1"],f1,abs_tol=1e-12)
                    aggregate_count+=1
    out=dict(official_blob=ref,case_entries=len(computed),aggregate_entries=aggregate_count,scores_sha256=sha(a.kit/"SCORES.json"))
    if a.write:save(a.kit/"OFFICIAL_CHECK.json",out)
    assert read(a.kit/"OFFICIAL_CHECK.json")==out
    print("official grade confirmed",out,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit",type=Path,default=HERE.parent)
    for name in ("parent","reader","traces","labels","scorer"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--write",action="store_true")
    verify(parser.parse_args())
