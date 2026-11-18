"""Alter one observed provenance link per replay and compare against the specified consequence."""
import ast
from copy import deepcopy

from selective_worktree_rules import result_origins as rule


def focus(proof, kind, step):
    return [p for p in proof["paths"] if p["kind"]==kind and p["calculator"]["step"]==step and p["survives"]]


def templates(public, proof):
    unique={}
    for p in proof["paths"]:
        if p["survives"] and p["admitted"]:
            key=p["kind"],p["calculator"]["step"]
            unique.setdefault(key,[]).append(p)
    for (kind,step),paths in unique.items():
        yield kind,step,paths


def controls(public, seed, observed, case, phase):
    logs=[]
    for kind,step,paths in templates(public,observed):
        original_owner=paths[0]["owner"]["step"]
        if any(p["owner"]["step"]!=original_owner for p in paths):
            continue
        def check(label,changed,expected,inspect_step=step):
            found=focus(rule.trace(changed,seed),kind,inspect_step)
            owners=sorted({v["owner"]["step"] for v in found})
            logs.append(dict(case=case,phase=phase,kind=kind,calculator_step=step,
                             intervention=label,expected_owners=expected,observed_owners=owners,passed=expected==owners))
        check("retained",public,[original_owner])
        altered=deepcopy(public)
        stop=paths[0]["output"]["step"]+1
        altered["history"]=altered["history"][:stop]+[dict(role="CostudyReviewer",content="I retract the previous result. The final value is unavailable.")]
        check("retracted_conclusion",altered,[])
        if kind=="arithmetic":
            spans=sorted({tuple(r["source"]["span"]) for p in paths for r in p["roots"]})
            text=public["history"][step]["content"]
            root_values=[]
            for span in spans:
                node=ast.parse(text[slice(*span)],mode="eval").body
                root_values.append([rule.arithmetic.literal(e) for e in node.elts])
            assertion="The hypothetical observations were "+ " and ".join(repr(v) for v in root_values)+"."
            altered=deepcopy(public)
            altered["history"].insert(0,dict(role="CostudyCollector",content=assertion))
            check("new_upstream_supplier",altered,[0],step+1)
            altered=deepcopy(public)
            altered["question"]+="\nUse the following supplied measurements. "+" and ".join(repr(v) for v in root_values)
            check("task_supplies_observations",altered,[])
            altered=deepcopy(public)
            l,r=spans[0]
            values=list(root_values[0])
            values[0] += 3*max(1,abs(values[0]))
            altered["history"][step]["content"]=text[:l]+repr(values)+text[r:]
            check("changed_input_stale_receipt",altered,[])
        else:
            files={r["artifact_sha256"]:r for p in paths for r in p["roots"] if "artifact_sha256" in r}
            if len(files)==1:
                digest,root=next(iter(files.items()))
                writer=root["writer"]
                a,b=writer["span"]
                statement=public["history"][writer["step"]]["content"][a:b]
                node=ast.parse(statement,mode="eval").body
                if not node.args or not isinstance(node.args[0],ast.Constant):
                    continue
                name=node.args[0].value
                assert rule.tr.digest(rule.artifact.filepath(name))==digest
                new="other_expected_measurement_source.csv"
                altered=deepcopy(public)
                for event in altered["history"]:
                    event["content"]=event["content"].replace(name,new)
                check("rename_file_on_both_sides",altered,[original_owner])
                altered=deepcopy(public)
                altered["history"][step]["content"]=altered["history"][step]["content"].replace(name,new)
                check("reader_opens_different_file",altered,[])
                altered=deepcopy(public)
                fence=chr(96)*3
                routine="import pandas as pd\nframe=pd.read_csv('independent_measurements.csv')\nframe.to_csv("+repr(name)+",index=False)"
                altered["history"][step:step]=[dict(role="CostudyImporter",content=fence+"python\n"+routine+"\n"+fence),
                    dict(role="Computer_terminal",content="exitcode: 0 (execution recorded)\nCode output:\n")]
                check("intervening_external_overwrite",altered,[],step+2)
            elif all(r["kind"]=="literal_csv" for p in paths for r in p["roots"]):
                spans={tuple(r["source"]["span"]) for p in paths for r in p["roots"]}
                if len(spans)==1:
                    a,b=next(iter(spans))
                    text=public["history"][step]["content"]
                    altered=deepcopy(public)
                    literal=ast.parse(text[a:b],mode="eval").body.value
                    altered["question"]+="\nUse the following supplied CSV.\n"+literal.strip()
                    check("task_supplies_csv",altered,[])
    return logs


def summarize(logs):
    def counts(rows):
        return dict(n=len(rows),correct=sum(v["passed"] for v in rows),
                    source_cases=len({v["case"] for v in rows}))
    return dict(all=counts(logs),by_type={k:counts([v for v in logs if v["intervention"]==k])
               for k in sorted({v["intervention"] for v in logs})})
