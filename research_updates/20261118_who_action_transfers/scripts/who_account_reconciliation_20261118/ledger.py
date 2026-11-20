"""Check an account export against the physical Who&When receipts; never infer a fee from tokens."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[2]
JOURNAL=PROJECT/"runs/who32_live_20261110_v1/api.json"
AUDIT=JOURNAL.parent/"AUDIT.json"
PIN="66c2cc836eff565ff3ec766d8da83b85c72027af7e54a8d9359f97ef58856dbc"
EPOCH=datetime(1970,1,1,tzinfo=timezone.utc)


@dataclass(frozen=True)
class Call:
    start: Decimal
    finish: Decimal
    inputs: int
    outputs: int


@dataclass(frozen=True)
class Bill:
    begin: Decimal
    end: Decimal
    inputs: int
    outputs: int
    fee: Decimal
    n: int = 1


def load_calls(source):
    raw=source.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PIN:
        raise ValueError("The journal does not match the frozen historical file.")
    doc=json.loads(raw,parse_float=Decimal)
    rows=doc["receipts"]
    assert doc["calls"]==len(rows)==len({r["call_index"] for r in rows})==677
    calls=[]
    for row in rows:
        u=row["usage"]
        assert row["status"]=="COMPLETE" and not row["dry_run"] and u["total_tokens"]==u["prompt_tokens"]+u["completion_tokens"]
        value=Call(Decimal(row["started_unix"]),Decimal(row["finished_unix"]),u["prompt_tokens"],u["completion_tokens"])
        assert value.start<=value.finish
        calls.append(value)
    assert sum(c.inputs+c.outputs for c in calls)==doc["used_tokens"]
    return calls


def seconds(iso):
    dt=datetime.fromisoformat(iso.replace("Z","+00:00"))
    if dt.tzinfo is None:
        raise ValueError("Every export interval needs a UTC offset.")
    d=dt-EPOCH
    return Decimal(d.days*86400+d.seconds)+Decimal(d.microseconds)/1000000


def count(s):
    if not s.isascii() or not s.isdecimal():
        raise ValueError("Counts must be non-negative integers.")
    return int(s)


def read_export(path,columns,grouped):
    # Column selection is explicit because provider exports and their localized headers can vary.
    names={"begin","end","input_tokens","output_tokens","charge_cny"}|({"requests"} if grouped else set())
    if columns and (not set(columns)<=names or len(set(columns.values()))!=len(columns)):
        raise ValueError("The column map must name unique fields in the selected format.")
    mapping={k:(columns or {}).get(k,k) for k in names}
    if len(set(mapping.values()))!=len(mapping):
        raise ValueError("One source column was mapped twice.")
    with path.open(encoding="utf-8-sig",newline="") as f:
        csv_rows=csv.DictReader(f)
        if csv_rows.fieldnames is None or len(set(csv_rows.fieldnames))!=len(csv_rows.fieldnames) or not set(mapping.values())<=set(csv_rows.fieldnames):
            raise ValueError("The export is missing a mapped field or has duplicate headers.")
        rows=[]
        for source in csv_rows:
            r={k:source[v].strip() for k,v in mapping.items()}
            amount=Decimal(r["charge_cny"])
            if not amount.is_finite() or amount<0:
                raise ValueError("Expected a non-negative actual CNY charge; adjustments must be reconciled separately.")
            b=Bill(seconds(r["begin"]),seconds(r["end"]),count(r["input_tokens"]),count(r["output_tokens"]),
                   amount,count(r["requests"]) if grouped else 1)
            if b.end<=b.begin:
                raise ValueError("Billing intervals must have a positive duration.")
            rows.append(b)
    return rows


def intersects(c,b,event):
    if event=="start":
        return b.begin<=c.start<b.end
    if event=="finish":
        return b.begin<=c.finish<b.end
    if event!="during":
        raise ValueError("Unrecognized timestamp basis.")
    return c.start<b.end and b.begin<=c.finish


def matching(candidates,forced=None):
    """Is a full one-to-one allocation possible, optionally requiring one specific edge?"""
    assigned={}
    reserved=None
    skip=None
    if forced is not None:
        skip,reserved=forced
        if reserved not in candidates[skip]:
            return False
    def put(i,seen):
        for j in candidates[i]:
            if j==reserved or j in seen:
                continue
            seen.add(j)
            if j not in assigned or put(assigned[j],seen):
                assigned[j]=i
                return True
        return False
    return all(put(i,set()) for i in sorted(range(len(candidates)),key=lambda x:len(candidates[x])) if i!=skip)


def requests(calls,bills,event):
    local=defaultdict(list)
    external=defaultdict(list)
    for c in calls:
        local[c.inputs,c.outputs].append(c)
    for i,b in enumerate(bills):
        external[b.inputs,b.outputs].append(i)
    unique,ambiguous,incomplete,capacity_conflicts=0,0,0,0
    selected=set()
    extra_candidates=0
    lower,upper=Decimal(0),Decimal(0)
    for pair,group in local.items():
        candidates=[[i for i in external[pair] if intersects(c,bills[i],event)] for c in group]
        if not matching(candidates):
            incomplete+=len(group)
            capacity_conflicts+=int(all(candidates))
            continue
        possible=[[j for j in edges if matching(candidates,(i,j))] for i,edges in enumerate(candidates)]
        union={j for edges in possible for j in edges}
        selected.update(union)
        unique+=sum(len(edges)==1 for edges in possible)
        ambiguous+=sum(len(edges)>1 for edges in possible)
        extra_candidates+=len(union)-len(group)
        if len(union)==len(group):
            amount=sum((bills[j].fee for j in union),Decimal(0))
            lower+=amount
            upper+=amount
        else:
            # Valid conservative bounds when the shared account has indistinguishable extra charges.
            lower+=sum(min(bills[j].fee for j in edges) for edges in possible)
            upper+=sum(max(bills[j].fee for j in edges) for edges in possible)
    full=incomplete==0
    return dict(local_calls=len(calls),export_rows=len(bills),uniquely_linked_calls=unique,
                ambiguous_row_identity_calls=ambiguous,calls_in_unmatchable_groups=incomplete,
                groups_with_row_capacity_conflict=capacity_conflicts,extra_compatible_rows=extra_candidates,
                rows_outside_feasible_groups=len(bills)-len(selected),all_calls_have_joint_matching=full,
                conditional_charge_cny=str(lower) if full and lower==upper else None,
                conditional_bounds_cny=[str(lower),str(upper)] if full else None)


def buckets(calls,bills,event):
    ordered=sorted(bills,key=lambda b:b.begin)
    if any(a.end>b.begin for a,b in zip(ordered,ordered[1:])):
        raise ValueError("Aggregate rows must be non-overlapping, for one declared account/key/model scope.")
    hits=[[] for _ in ordered]
    missing=ambiguous=0
    for c in calls:
        found=[i for i,b in enumerate(ordered) if intersects(c,b,event)]
        if len(found)==1:
            hits[found[0]].append(c)
        elif not found:
            missing+=1
        else:
            ambiguous+=1
    participating=[(b,part) for b,part in zip(ordered,hits) if part]
    disagree=sum((b.n,b.inputs,b.outputs)!=(len(g),sum(c.inputs for c in g),sum(c.outputs for c in g)) for b,g in participating)
    ready=not missing and not ambiguous and not disagree and bool(calls)
    return dict(local_calls=len(calls),participating_buckets=len(participating),uncovered=missing,
                ambiguous_interval_calls=ambiguous,mismatched_bucket_totals=disagree,all_totals_match=ready,
                conditional_charge_cny=str(sum((b.fee for b,g in participating),Decimal(0))) if ready else None)


def profile(calls):
    hist=json.loads(AUDIT.read_text(encoding="utf-8"))["cost_reconciliation"]
    schemes={}
    for width in (1,60,3600,86400):
        bins=[c.finish//width*width for c in calls]
        probes=[Bill(b,b+width,c.inputs,c.outputs,Decimal(0)) for b,c in zip(bins,calls)]
        analysis=requests(calls,probes,"during")
        schemes[str(width)]=dict(occupied_utc_buckets=len(set(bins)),
            requests_straddling_a_bucket=sum(c.start//width!=c.finish//width for c in calls),
            unique_in_reconstructed_export=analysis["uniquely_linked_calls"],
            ambiguous_in_reconstructed_export=analysis["ambiguous_row_identity_calls"])
    return dict(journal_sha256=PIN,physical_calls=len(calls),inputs=sum(c.inputs for c in calls),
           outputs=sum(c.outputs for c in calls),distinct_token_pairs=len({(c.inputs,c.outputs) for c in calls}),
           time_basis="Constructed row buckets use finish time in UTC. Candidate matching admits any instant "
                      "between each original start and finish. The counterfactual export contains no outside requests.",
           bucket_seconds=schemes,provider_export_present=False,verified_payable_cny=None,
           historical_estimate_cny=hist["token_based_estimate_cny"],observed_balance_decrease_cny=hist["observed_account_balance_decrease_cny"],
           unexplained_cny=hist["unexplained_difference_cny"],new_provider_calls=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("profile","compare"))
    parser.add_argument("--export",type=Path)
    parser.add_argument("--kind",choices=("request","aggregate"),default="request")
    parser.add_argument("--event",choices=("start","finish","during"),default="during")
    parser.add_argument("--column-map",type=Path,help="JSON mapping canonical columns to the headers of the supplied CSV.")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    local=load_calls(JOURNAL)
    if args.command=="profile":
        answer=profile(local)
    else:
        if not args.export:
            parser.error("--export is required for compare")
        try:
            mapping=json.loads(args.column_map.read_text(encoding="utf-8-sig")) if args.column_map else None
            billed=read_export(args.export,mapping,args.kind=="aggregate")
            result=(requests if args.kind=="request" else buckets)(local,billed,args.event)
        except (ValueError,InvalidOperation) as exc:
            parser.error(str(exc))
        answer=dict(export_sha256=hashlib.sha256(args.export.read_bytes()).hexdigest(),journal_sha256=PIN,
                    granularity=args.kind,event=args.event,result=result,
                    assumptions="The supplied rows must be an authentic complete export of the relevant billing "
                                "scope with CNY charges. Matching by time and token counts establishes compatibility. "
                                "Validate provenance, cash adjustments and activity outside the run separately.")
    render=json.dumps(answer,ensure_ascii=False,indent=2)+"\n"
    if args.output:
        with args.output.open("x",encoding="utf-8") as f:
            f.write(render)
    else:
        print(render,end="")
