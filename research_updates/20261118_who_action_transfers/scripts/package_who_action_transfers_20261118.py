"""Publish the typed-transfer study and its local replay dependencies as an additive snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import package_who_graph_competition_20261118 as previous

PROJECT = previous.PROJECT
PRIOR = previous.STAGE
STAGE = PROJECT/"reports/github_updates/who_action_transfers_20261118"
RUN = PROJECT/"runs/who_action_transfers184_20261118_01"
RANK = PROJECT/"runs/who_transfer_retrieval184_20261118_01"
STABLE = PROJECT/"runs/who_transfer_stability184_20261118_01"
CERT = PROJECT/"runs/who_distinguishing_actions184_20261118_01"
PARENT = "b3d313b8a8f53817fba5065b9e9b56980b4aea21"
PREFIX = "research_updates/20261118_who_action_transfers/"
REPORT = "reports/WhoWhen_调度与执行记录定位实验_20261118.txt"
NEXT = "reports/NEXT_WHO_ACTION_TRANSFERS_20261118.json"
load, sha = previous.load, previous.sha


def save(file, value):
    (STAGE/file).write_bytes((json.dumps(value, ensure_ascii=False, indent=2)+"\n").encode("utf-8"))


def leaves(tree):
    assert not tree["truncated"]
    return {v["path"]:(v["mode"],v["type"],v["sha"]) for v in tree["tree"] if v["type"] != "tree"}


def prepare():
    previous_proof = load(PRIOR/"UPLOAD_VERIFIED.json")
    assert previous_proof["passed"] and previous_proof["commit"] == PARENT
    parent_tree = load(PRIOR/"REMOTE_TREE.json")
    assert parent_tree["sha"] == previous_proof["tree"] and not any(k.startswith(PREFIX) for k in leaves(parent_tree))
    done, audit, scores = (load(RUN/n) for n in ("DONE.json", "AUDIT.json", "SCORES.json"))
    note = load(PROJECT/NEXT)
    assert done["passed"] and done["scores"] == sha(RUN/"SCORES.json") and done["audit"] == scores["audit_sha256"] == sha(RUN/"AUDIT.json")
    assert audit["passed"] and audit["verified_single_entry"] == audit["matched_parent_decisions_and_ledgers"] == 184
    assert audit["predictions_sha256"] == scores["predictions_sha256"] == sha(RUN/"PREDICTIONS.json")
    assert note["joint"] == {a:m["joint"] for a,m in scores["summary"]["all"]["arms"].items()}
    assert note["resources"] == {k:audit[k] for k in ("logical_calls","logical_tokens","physical_new_calls")}
    coverage = load(RUN/"TRANSFER_COVERAGE.json")
    assert coverage["passed"] and coverage["post_score"] and coverage["score_sha256"] == done["scores"]
    rank_done = load(RANK/"DONE.json")
    rank_score, rank_audit = load(RANK/"SCORES.json"), load(RANK/"AUDIT.json")
    assert rank_done["score_sha256"] == sha(RANK/"SCORES.json") and rank_done["audit_sha256"] == rank_score["audit_sha256"] == sha(RANK/"AUDIT.json")
    assert rank_audit["passed"] and rank_audit["matched_source_ledgers"] == rank_audit["verified_single_case_entry"] == 184
    assert rank_score["predictions_sha256"] == rank_audit["predictions_sha256"] == sha(RANK/"PREDICTIONS.json")
    assert note["retrieval_joint"] == {a:m["joint"] for a,m in rank_score["summary"]["all"]["arms"].items()}
    stable_done, stable_score, stable_audit = (load(STABLE/n) for n in ("DONE.json","SCORES.json","AUDIT.json"))
    assert stable_done["score_sha256"] == sha(STABLE/"SCORES.json") and stable_done["audit_sha256"] == stable_score["audit_sha256"] == sha(STABLE/"AUDIT.json")
    assert stable_audit["passed"] and stable_audit["verified_single_case_entry"] == stable_audit["matched_unfiltered_decisions"] == 184
    assert sha(STABLE/"PREDICTIONS.json") == stable_audit["predictions_sha256"] == stable_score["predictions_sha256"]
    assert note["stability_joint"] == {a:m["joint"] for a,m in stable_score["summary"]["all"]["arms"].items()}
    cert_done, cert_results, cert_audit = (load(CERT/n) for n in ("DONE.json","SCORES.json","AUDIT.json"))
    assert cert_done["score_sha256"] == sha(CERT/"SCORES.json") and cert_done["audit_sha256"] == cert_results["audit_sha256"] == sha(CERT/"AUDIT.json")
    assert cert_audit["passed"] and cert_audit["independent_single_case_entry"] == cert_audit["exact_parent_ledgers"] == 184
    assert cert_audit["verified_distinguishing_spans"] > 0 and sha(CERT/"PREDICTIONS.json") == cert_results["predictions_sha256"] == cert_audit["predictions_sha256"]
    assert note["distinct_joint"] == {a:m["joint"] for a,m in cert_results["summary"]["all"]["arms"].items()}
    production = PROJECT/note["retained"]["run"]
    proof = load(production/"AUDIT.json")
    assert proof["passed"] and proof["counts"] == {k:note["retained"]["agent" if k=="actor" else k] for k in ("actor","step","joint")}
    assert proof["exact_owned_policy_outputs"] == proof["exact_per_case_ledgers"] == 184 and proof["checks_only_owned_field"]
    assert proof["decisions_sha256"] == sha(production/"DECISIONS.json") and proof["reference_score_sha256"] == cert_done["score_sha256"]
    assert all(sha(production/k)==v for k,v in load(production/"DECISIONS_FROZEN.json").items())
    assert all(sha(PROJECT/p) == key for p,key in load(RUN/"PROTOCOL.json")["code"].items())
    paths = {PROJECT/REPORT, PROJECT/NEXT, Path(__file__).resolve(), Path(previous.__file__).resolve()}
    paths.update(PROJECT/p for p in load(RUN/"PROTOCOL.json")["code"])
    for study in (RANK, STABLE, CERT):
        for file, key in load(study/"PROTOCOL.json")["code"].items():
            assert sha(PROJECT/file) == key
            paths.add(PROJECT/file)
    paths.add(PROJECT/"scripts/diagnose_who_transfer_coverage_20261118.py")
    paths.add(PROJECT/"worktrees/followup_20261111/v28_upgrade/draft_rsi/__init__.py")
    paths.update(RUN/n for n in ("PROTOCOL.json","PROTOCOL_FROZEN.json","PREDICTIONS.json","PREDICTIONS_FROZEN.json",
                                 "AUDIT.json","SCORES.json","DONE.json","TRANSFER_COVERAGE.json"))
    paths.update(RUN.glob("OFFICIAL_*.txt"))
    paths.update(RANK/n for n in ("PROTOCOL.json","PROTOCOL_FROZEN.json","PREDICTIONS.json","PREDICTIONS_FROZEN.json",
                                  "EXPERIENCE.json","AUDIT.json","SCORES.json","DONE.json"))
    paths.update(RANK.glob("OFFICIAL_*.txt"))
    paths.update(STABLE/n for n in ("PROTOCOL.json","PROTOCOL_FROZEN.json","PREDICTIONS.json","PREDICTIONS_FROZEN.json",
                                    "AUDIT.json","SCORES.json","DONE.json"))
    paths.update(STABLE.glob("OFFICIAL_*.txt"))
    paths.update(CERT/n for n in ("PROTOCOL.json","PROTOCOL_FROZEN.json","PREDICTIONS.json","PREDICTIONS_FROZEN.json",
                                  "AUDIT.json","SCORES.json","DONE.json"))
    paths.update(CERT.glob("OFFICIAL_*.txt"))
    paths.update((PROJECT/"scripts/who_owned_transfer_20261118").glob("*.py"))
    paths.update(production/n for n in ("PROTOCOL.json","DECISIONS_FROZEN.json","DECISIONS.json","AUDIT.json"))
    paths.update(production.glob("OFFICIAL_*.txt"))
    single = PROJECT/"runs/who_selective_terminal184_20261118_02"
    paths.update(single/n for n in ("DECISIONS.json","DECISIONS_FROZEN.json","AUDIT.json","FAILURE_COVERAGE.json"))
    deploy = PROJECT/"runs/who_graph_deployment184_20261118_01"
    paths.update(deploy/n for n in ("PUBLIC_COHORT.json","SCORES.json"))
    entries, expected = [], {}
    for path in sorted(paths):
        source = path.read_bytes()
        text = source.decode("utf-8")
        if path.suffix == ".json":
            document = json.loads(text)
            if path == RUN/"AUDIT.json":
                counts = document.pop("transfer_counts")
                assert set(counts) == {"execution","delegation","completion"}
                assert all(type(v) is int and v >= 0 for v in counts.values())
            previous.check(document)
        assert not re.search(r"sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{24,}|github_pat_[A-Za-z0-9_]{20,}", text)
        name = PREFIX + path.relative_to(PROJECT).as_posix()
        expected[name] = hashlib.sha1(b"blob "+str(len(source)).encode()+b"\0"+source).hexdigest()
        entries.append(dict(path=name, mode="100644", type="blob", content=text))
    STAGE.mkdir(parents=True,exist_ok=True)
    base = previous.REPO + "/blob/"+previous.BRANCH+"/"+PREFIX
    intro = note["pr_summary"]+"\n\n"+f"[中文实验报告]({base}{REPORT}) · [逐例配对结果]({base}{CERT.relative_to(PROJECT).as_posix()}/SCORES.json)\n\n"
    (STAGE/"PR_BODY.txt").write_bytes((intro+load(PRIOR/"PR.json")["body"].strip()+"\n").encode("utf-8"))
    save("EXPECTED.json", dict(parent=PARENT, base_tree=parent_tree["sha"], files=expected))
    save("TREE_INPUT.json", dict(base_tree=parent_tree["sha"], tree=entries))
    print(json.dumps(dict(parent=PARENT, added=len(entries))))


def verify():
    expected, tree, commit, pr = (load(STAGE/n) for n in ("EXPECTED.json","REMOTE_TREE.json","COMMIT.json","PR.json"))
    prior = load(PRIOR/"REMOTE_TREE.json")
    assert expected["parent"] == PARENT and prior["sha"] == expected["base_tree"]
    assert [v["sha"] for v in commit["parents"]] == [PARENT] and commit["tree"]["sha"] == tree["sha"]
    assert pr["headRefOid"] == commit["sha"] and pr["headRefName"] == previous.BRANCH and pr["baseRefName"] == "main"
    assert pr["url"] == previous.REPO+"/pull/1" and pr["isDraft"] and pr["state"] == "OPEN"
    assert pr["body"].strip().replace("\r\n","\n") == (STAGE/"PR_BODY.txt").read_text(encoding="utf-8").strip()
    new = {k:("100644","blob",v) for k,v in expected["files"].items()}
    inherited = leaves(prior)
    assert set(inherited).isdisjoint(new) and leaves(tree) == inherited|new
    receipt = dict(passed=True, commit=commit["sha"], parent=PARENT, tree=tree["sha"], pr=pr["url"],
                   new_files=len(new), inherited_unchanged=len(inherited))
    save("UPLOAD_VERIFIED.json", receipt)
    print(json.dumps(receipt))


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("phase", choices=("prepare","verify"))
    (prepare if arg.parse_args().phase == "prepare" else verify)()
