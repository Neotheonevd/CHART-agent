"""Publish both source-checked studies alongside the previous snapshot on the research branch."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import package_who_action_transfers_20261118 as prior

PROJECT = prior.PROJECT
STAGE = PROJECT / "reports/github_updates/who_browser_evidence_20261118"
PARENT = "dbe36b11fdb576c28b0a44899c1d28450bc3ec93"
PREFIX = prior.PREFIX
BRANCH = prior.previous.BRANCH
REPO = prior.previous.REPO
REPORT = "reports/WhoWhen_浏览器动作证据与调度裁决_20261118.txt"
NEXT = "reports/NEXT_WHO_BROWSER_EVIDENCE_20261118.json"
STUDIES = ("who_observed_requirements184_20261118_01", "who_decision_delivery184_20261118_01")
load, sha = prior.load, prior.sha


def save(name, value):
    (STAGE / name).write_bytes((json.dumps(value, ensure_ascii=False, indent=2)+"\n").encode("utf-8"))


def git_blob(raw):
    return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()


def prepare():
    receipt = load(prior.STAGE / "UPLOAD_VERIFIED.json")
    old_tree = load(prior.STAGE / "REMOTE_TREE.json")
    assert receipt["passed"] and receipt["commit"] == PARENT and receipt["tree"] == old_tree["sha"]
    inherited = prior.leaves(old_tree)
    paths = {PROJECT / REPORT, PROJECT / NEXT, Path(__file__).resolve()}
    note = load(PROJECT / NEXT)
    for i, name in enumerate(STUDIES):
        folder = PROJECT / "runs" / name
        protocol, audit, scores, done = (load(folder / n) for n in ("PROTOCOL.json","AUDIT.json","SCORES.json","DONE.json"))
        assert done["passed"] and scores["passed"] and audit["passed"]
        assert sha(folder / "PROTOCOL.json") == load(folder / "PROTOCOL_FROZEN.json")["sha256"] == audit["protocol_sha256"]
        assert sha(folder / "SCORES.json") == done["score_sha256"]
        assert sha(folder / "AUDIT.json") == done["audit_sha256"] == scores["audit_sha256"]
        assert sha(folder / "PREDICTIONS.json") == scores["predictions_sha256"] == audit["predictions_sha256"]
        assert all(sha(folder / n) == h for n,h in load(folder / "PREDICTIONS_FROZEN.json").items())
        assert audit["exact_parent_ledgers"] == len(scores["per_case"]) == protocol["n"] == 184
        assert note["resources"] == {k: audit[k] for k in note["resources"]} and audit["physical_new_calls"] == 0
        assert note["conditions"][name] == {k:v["joint"] for k,v in scores["summary"]["all"]["arms"].items()}
        if i == 0:
            assert audit["independent_single_arm_entries"] == 184 and audit["controlled_sha256"] == sha(folder / "CONTROLLED.json")
            assert load(folder / "CONTROLLED.json")["summary"] == audit["controlled"]
            paths.add(folder / "CONTROLLED.json")
        else:
            assert audit["exact_previous_relaxed"] == audit["independent_single_entries"] == 184
            assert all(sha(PROJECT/"runs"/STUDIES[0]/n) == h for n,h in protocol["previous"].items())
        for n,h in protocol["code"].items():
            assert sha(PROJECT/n) == h
            paths.add(PROJECT/n)
        paths.update(folder / n for n in ("PROTOCOL.json","PROTOCOL_FROZEN.json","PREDICTIONS.json","PREDICTIONS_FROZEN.json",
                                          "AUDIT.json","SCORES.json","DONE.json"))
        paths.update(folder.glob("OFFICIAL_*.txt"))
    entries, expected = [], {}
    for path in sorted(paths):
        raw = path.read_bytes()
        content = raw.decode("utf-8")
        assert not re.search(r"sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{24,}|github_pat_[A-Za-z0-9_]{20,}", content)
        if path.suffix == ".json":
            prior.previous.check(json.loads(content))
        key = PREFIX + path.relative_to(PROJECT).as_posix()
        digest = git_blob(raw)
        if key in inherited:
            assert inherited[key] == ("100644","blob",digest), key
            continue
        expected[key] = digest
        entries.append(dict(path=key, mode="100644", type="blob", content=content))
    STAGE.mkdir(parents=True, exist_ok=True)
    save("EXPECTED.json",dict(parent=PARENT,base_tree=old_tree["sha"],files=expected))
    save("TREE_INPUT.json",dict(base_tree=old_tree["sha"],tree=entries))
    base = f"{REPO}/blob/{BRANCH}/{PREFIX}"
    old_text = load(prior.STAGE / "PR.json")["body"].strip()
    refs = f"[中文报告]({base}{REPORT}) · [逐例复核]({base}runs/{STUDIES[1]}/SCORES.json)"
    (STAGE/"PR_BODY.txt").write_bytes((note["summary"]+"\n\n"+refs+"\n\n"+old_text+"\n").encode("utf-8"))
    print(json.dumps(dict(added=len(entries),inherited=len(inherited))))


def verify_tree():
    expected = load(STAGE/"EXPECTED.json")
    before = prior.leaves(load(prior.STAGE/"REMOTE_TREE.json"))
    tree = load(STAGE/"REMOTE_TREE.json")
    assert load(STAGE/"TREE_RECEIPT.json")["sha"] == tree["sha"]
    additions = {k:("100644","blob",h) for k,h in expected["files"].items()}
    assert set(before).isdisjoint(additions) and prior.leaves(tree) == before | additions
    return tree["sha"], len(before), len(additions)


def commit_input():
    tree, _, _ = verify_tree()
    save("COMMIT_INPUT.json",dict(message="Separate planning decisions from copied browser instructions on Who&When",
                                  tree=tree,parents=[PARENT]))


def ref_input():
    tree, _, _ = verify_tree()
    commit = load(STAGE/"COMMIT.json")
    assert commit["tree"]["sha"] == tree and [p["sha"] for p in commit["parents"]] == [PARENT]
    save("REF_INPUT.json",dict(sha=commit["sha"],force=False))


def verify():
    tree, old, new = verify_tree()
    commit, pr = load(STAGE/"COMMIT.json"), load(STAGE/"PR.json")
    assert commit["tree"]["sha"] == tree and [p["sha"] for p in commit["parents"]] == [PARENT]
    assert pr["url"] == REPO+"/pull/1" and pr["headRefOid"] == commit["sha"] and pr["isDraft"] and pr["state"] == "OPEN"
    assert pr["headRefName"] == BRANCH and pr["baseRefName"] == "main"
    assert pr["body"].replace("\r\n","\n").strip() == (STAGE/"PR_BODY.txt").read_text(encoding="utf-8").strip()
    receipt = dict(passed=True,commit=commit["sha"],parent=PARENT,tree=tree,pr=pr["url"],new_files=new,inherited_unchanged=old)
    save("UPLOAD_VERIFIED.json",receipt)
    print(json.dumps(receipt))


if __name__ == "__main__":
    commands = dict(prepare=prepare, commit_input=commit_input, ref_input=ref_input, verify=verify)
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=commands)
    commands[parser.parse_args().phase]()
