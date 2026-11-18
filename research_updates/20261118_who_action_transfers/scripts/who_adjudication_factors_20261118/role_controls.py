"""Compare nomination coverage with uniform placements that preserve opportunity, speaker and chronology."""

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile

import nominate

s,a=nominate.s,nominate.a
load,save,sha=nominate.load,nominate.save,nominate.sha
OUT=s.ROOT/"runs/who_third_coordinate_controls184_20261118_01"
MODES=("count","speaker","speaker_side_authorship")


def prepare():
    rows,_=nominate.verify()
    records=load(nominate.OUT/"PREDICTIONS.json")
    base=load(nominate.cohort.OUT/"PREDICTIONS.json")
    items=[]
    for row,rec,ref in zip(rows,records,base,strict=True):
        case=row["case"]
        assert case==rec["case"]==ref["case"]
        public=s.public_case(row)
        trace=nominate.policy.text.Trace(public,a.b.registry(public))
        native=ref["arms"][nominate.cohort.DEFAULT]
        seed=native["diagnosis"].get("seed")
        excluded={v["step"] for v in (native["decision"],seed,native["diagnosis"].get("alternative")) if v}
        candidates=[v["decision"]["step"] for v in rec["additional"]]
        assert len(set(candidates))==len(candidates)
        available={i:trace.coord(i)["agent"] for i in trace.cards if i not in excluded}
        assert set(candidates)<=available.keys()
        anchor=seed["step"] if seed else None
        plans={}
        for mode in MODES:
            pools=defaultdict(list)
            for i,actor in available.items():
                key=("all",) if mode=="count" else (actor,)
                if mode=="speaker_side_authorship":
                    key+=(0 if anchor is None else (1 if i>anchor else -1), i in trace.units)
                pools[key].append(i)
            plans[mode]=[dict(stratum=list(key),count=len(set(v)&set(candidates)),eligible=v)
                         for key,v in pools.items() if set(v)&set(candidates)]
            assert sum(v["count"] for v in plans[mode])==len(candidates)
        items.append(dict(case=case,candidates=candidates,actors=available,plans=plans))
    OUT.mkdir(exist_ok=False)
    save(OUT/"CONTROL_PLANS.json",items)
    save(OUT/"PROTOCOL.json",dict(design="Post hoc specificity check after 7 additional correct nominations were observed. Freeze control sets on all 184 traces from public inputs and actor/step predictions alone. Preserve nomination count per case. Add controls matching the named speaker and then whether the step precedes the seed and is an authored source. Allow the actually selected coordinates in the null population. Sample without replacement within each cell. Sum independent per-trace Bernoulli coverage; compare all traces and the previously diagnosed 85 unrepresented misses. This is a conditional randomization reference, not unseen validation or deployable accuracy.",
        n=184,predictions=sha(nominate.OUT/"PREDICTIONS.json"),prior=sha(nominate.cohort.OUT/"PREDICTIONS.json"),
        code_sha256=sha(Path(__file__)),plans_sha256=sha(OUT/"CONTROL_PLANS.json")))
    save(OUT/"PROTOCOL_FROZEN.json",{"sha256":sha(OUT/"PROTOCOL.json")})


def distribution(probabilities):
    dist=[1.]
    for p in probabilities:
        nxt=[0.]*(len(dist)+1)
        for i,mass in enumerate(dist):
            nxt[i]+=mass*(1-p);nxt[i+1]+=mass*p
        dist=nxt
    assert abs(sum(dist)-1)<1e-10
    return dist


def grade():
    p=load(OUT/"PROTOCOL.json");items=load(OUT/"CONTROL_PLANS.json")
    assert sha(OUT/"PROTOCOL.json")==load(OUT/"PROTOCOL_FROZEN.json")["sha256"]
    assert p["code_sha256"]==sha(Path(__file__)) and p["plans_sha256"]==sha(OUT/"CONTROL_PLANS.json")
    assert p["predictions"]==sha(nominate.OUT/"PREDICTIONS.json") and p["prior"]==sha(nominate.cohort.OUT/"PREDICTIONS.json")
    scorer,pin=nominate.fixed.official_parser().parser()
    labels={r["case"]:r for r in load(a.b.B.FACTS/"COHORT.json")}
    previous={r["case"]:r["category"] for r in load(nominate.attrition.OUT/"FAILURES.json")["per_case"]}
    actors=sorted({actor for r in items for actor in r["actors"].values()})
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        f=Path(tmp)/"coordinates.txt"
        f.write_text("\n".join(f"Prediction for {i}.json:\nAgent Name: {actor}\nStep Number: 0\n" for i,actor in enumerate(actors)),encoding="utf8")
        with redirect_stdout(io.StringIO()):
            decoded=scorer.read_predictions(str(f))
    forms={actor:decoded.get(str(i)+".json",{}).get("predicted_agent") for i,actor in enumerate(actors)}
    outcomes=[]
    for row in items:
        case=row["case"]
        source=labels[case]
        assert s.sha(source["source"])==source["source_sha256"]
        who,step=scorer.read_actual_data(source["source"])
        valid=str(int(step))==step and step in row["actors"] and forms[row["actors"][step]]==who
        i=int(step)
        chances={}
        for mode in MODES:
            chances[mode]=sum(v["count"]/len(v["eligible"]) for v in row["plans"][mode] if valid and i in v["eligible"])
            assert 0<=chances[mode]<=1
        outcomes.append(dict(case=case,actual=valid and i in row["candidates"],probabilities=chances))
    result={}
    for label,group in (("all",outcomes),("uncovered85",[r for r in outcomes if previous[r["case"]]=="neither_seed_nor_proposal_correct"])):
        observed=sum(r["actual"] for r in group);result[label]={}
        for mode in MODES:
            probabilities=[r["probabilities"][mode] for r in group]
            distribution_mass=distribution(probabilities)
            def quantile(q):
                acc=0.
                for j,num in enumerate(distribution_mass):
                    acc+=num
                    if acc>=q:
                        return j
            result[label][mode]=dict(n=len(group),observed=observed,expected=sum(probabilities),
                central_95=[quantile(.025),quantile(.975)],prob_at_least_observed=sum(distribution_mass[observed:]))
    assert result["all"]["count"]["observed"]==load(nominate.OUT/"COVERAGE.json")["pools"]["all"]["covered"]
    save(OUT/"RESULT.json",dict(passed=True,results=result,by_case=outcomes,official_scorer_sha256=pin,
        protocol_sha256=sha(OUT/"PROTOCOL.json"),plan_sha256=p["plans_sha256"],new_remote_calls=0,new_cost_cny=0))
    print(result,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("prepare","score"))
    {"prepare":prepare,"score":grade}[cli.parse_args().stage]()
