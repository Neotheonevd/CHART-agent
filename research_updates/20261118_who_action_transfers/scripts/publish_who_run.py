"""Stage a sealed Who&When study and verify its add-only GitHub research-branch update."""
import argparse
import json
from pathlib import Path
import re

import package_who_browser_evidence_20261118 as common

project, load, sha = common.PROJECT, common.load, common.sha


def within(relative):
    path=(project/relative).resolve()
    if not path.is_relative_to(project):
        raise ValueError("Outside the research workspace")
    return path


class Publication:
    def __init__(self,manifest):
        self.manifest=within(manifest)
        self.data=load(self.manifest)
        self.prior=within(self.data["previous_publication"])
        self.dest=within(self.data["publication"])
        self.parent=self.data["research_parent"]

    def save(self,name,value):
        (self.dest/name).write_bytes((json.dumps(value,ensure_ascii=False,indent=2)+"\n").encode("utf-8"))

    def prepare(self):
        note=self.data; run=within(note["study"]); report=within(note["report"])
        tree=load(self.prior/"REMOTE_TREE.json")
        receipt=load(self.prior/"UPLOAD_VERIFIED.json")
        assert receipt["passed"] and receipt["commit"]==self.parent and receipt["tree"]==tree["sha"]
        done,audit,scores,protocol=(load(run/p) for p in ("DONE.json","AUDIT.json","SCORES.json","PROTOCOL.json"))
        assert done["passed"] and scores["passed"] and audit["passed"] and audit["exact_parent_ledgers"]==184
        assert done["score_sha256"]==sha(run/"SCORES.json") and done["audit_sha256"]==scores["audit_sha256"]==sha(run/"AUDIT.json")
        assert scores["predictions_sha256"]==audit["predictions_sha256"]==sha(run/"PREDICTIONS.json")
        assert audit["protocol_sha256"]==sha(run/"PROTOCOL.json")==load(run/"PROTOCOL_FROZEN.json")["sha256"]
        assert all(sha(run/k)==v for k,v in load(run/"PREDICTIONS_FROZEN.json").items())
        assert note["all_joint"]=={k:v["joint"] for k,v in scores["summary"]["all"]["arms"].items()}
        assert all(sha(within(k))==v for k,v in protocol["code"].items())
        paths={Path(__file__).resolve(),self.manifest,report,*(within(p) for p in protocol["code"])}
        paths.update(run/n for n in ("DONE.json","AUDIT.json","SCORES.json","PROTOCOL.json","PROTOCOL_FROZEN.json","PREDICTIONS.json","PREDICTIONS_FROZEN.json"))
        paths.update(run.glob("OFFICIAL_*.txt"))
        for rel,h in note["additional_verified_files"].items():
            f=within(rel)
            assert sha(f)==h
            paths.add(f)
        entries, added=[],{}
        before=common.prior.leaves(tree)
        for f in sorted(paths):
            raw=f.read_bytes();body=raw.decode("utf-8")
            if f.suffix==".json":
                common.prior.previous.check(json.loads(body))
            assert not re.search(r"sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{24,}|github_pat_[A-Za-z0-9_]{20,}",body)
            dest=common.PREFIX+f.relative_to(project).as_posix();blob=common.git_blob(raw)
            if dest in before:
                assert before[dest]==("100644","blob",blob),dest
                continue
            entries.append(dict(path=dest,mode="100644",type="blob",content=body));added[dest]=blob
        self.dest.mkdir(parents=True,exist_ok=True)
        self.save("TREE_INPUT.json",dict(base_tree=tree["sha"],tree=entries))
        self.save("EXPECTED.json",dict(parent=self.parent,base_tree=tree["sha"],files=added))
        root=f"{common.REPO}/blob/{common.BRANCH}/{common.PREFIX}"
        links=f"[中文报告]({root}{note['report']}) · [逐例评分]({root}{note['study']}/SCORES.json)"
        pr=note["summary"]+"\n\n"+links+"\n\n"+load(self.prior/"PR.json")["body"].strip()+"\n"
        (self.dest/"PR_BODY.txt").write_bytes(pr.encode("utf-8"))
        print(json.dumps(dict(new_files=len(added),parent=self.parent)))

    def tree(self):
        expected=load(self.dest/"EXPECTED.json");base=load(self.prior/"REMOTE_TREE.json");actual=load(self.dest/"REMOTE_TREE.json")
        assert expected["parent"]==self.parent and expected["base_tree"]==base["sha"]
        assert actual["sha"]==load(self.dest/"TREE_RECEIPT.json")["sha"]
        before=common.prior.leaves(base);added={p:("100644","blob",h) for p,h in expected["files"].items()}
        assert before.keys().isdisjoint(added) and common.prior.leaves(actual)==before|added
        return actual["sha"],len(before),len(added)

    def commit_input(self):
        tree,_,_=self.tree()
        self.save("COMMIT_INPUT.json",dict(tree=tree,parents=[self.parent],message=self.data["commit_title"]))

    def ref_input(self):
        tree,_,_=self.tree();commit=load(self.dest/"COMMIT.json")
        assert commit["tree"]["sha"]==tree and [p["sha"] for p in commit["parents"]]==[self.parent]
        self.save("REF_INPUT.json",dict(sha=commit["sha"],force=False))

    def verify(self):
        tree,count,added=self.tree();commit=load(self.dest/"COMMIT.json");pr=load(self.dest/"PR.json")
        assert [p["sha"] for p in commit["parents"]]==[self.parent] and commit["tree"]["sha"]==tree
        assert pr["headRefOid"]==load(self.dest/"REF_RECEIPT.json")["object"]["sha"]==commit["sha"]
        assert pr["headRefName"]==common.BRANCH and pr["baseRefName"]=="main" and pr["isDraft"] and pr["state"]=="OPEN" and pr["url"]==common.REPO+"/pull/1"
        assert pr["body"].replace("\r\n","\n").strip()==(self.dest/"PR_BODY.txt").read_text(encoding="utf-8").strip()
        proof=dict(passed=True,commit=commit["sha"],parent=self.parent,tree=tree,pr=pr["url"],new_files=added,inherited_unchanged=count)
        self.save("UPLOAD_VERIFIED.json",proof);print(json.dumps(proof))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("manifest");parser.add_argument("phase",choices=("prepare","commit_input","ref_input","verify"))
    args=parser.parse_args()
    getattr(Publication(args.manifest),args.phase)()
