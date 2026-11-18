"""Estimate provider waiting time from individually bound physical receipts, without contacting an API."""
from math import ceil, isfinite
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().with_name("who_dynamic_wire_20261118")))
import wire_study as s


def duration(charge,source):
    matches=source.index[charge["request"]]
    _,receipt=matches[charge["response"]]
    assert len(matches)==1 and receipt["usage"]["total_tokens"]==charge["tokens"] and receipt["status"]=="COMPLETE"
    seconds=receipt["finished_unix"]-receipt["started_unix"]
    assert isfinite(seconds) and seconds>=0
    return seconds


def summaries(records,arm,source):
    requests=[]
    per_case=[]
    lanes=[0.0]*4
    for record in records:
        answer=record["arms"][arm]
        times=[duration(c,source) for c in [answer["seed_charge"],*answer["charges"]]]
        requests.extend(times)
        case=sum(times)
        per_case.append(case)
        i=min(range(len(lanes)),key=lanes.__getitem__)
        lanes[i]+=case
    ordered=sorted(requests)
    return dict(cases=len(per_case),calls=len(requests),sum_provider_seconds=round(sum(requests),2),
                median_request_seconds=round(ordered[ceil(.50*len(ordered))-1],2),
                p90_request_seconds=round(ordered[ceil(.90*len(ordered))-1],2),
                maximum_case_seconds=round(max(per_case),2),
                simulated_four_lanes_seconds=round(max(lanes),2))


if __name__=="__main__":
    s.verify()
    data=s.frozen()
    with s.offline():
        source=s.Sources()
        estimate={a:summaries(data,a,source) for a in ("retained80","fixed_separate")}
    s.save(s.OUT/"HISTORICAL_TIMING.json",dict(basis="Historical completed receipt finish minus start. "
           "Four lanes are a simulation in frozen case order. Real concurrency, provider queues, retries and future branching may differ.",
           predictions_sha256=s.sha(s.OUT/"PREDICTIONS.json"),arms=estimate,remote_calls=0))
    print(estimate)
