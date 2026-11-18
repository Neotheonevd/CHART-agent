"""Package sealed Who&When decisions and verify an additive update to the research PR."""
import argparse
import hashlib
import json
from pathlib import Path
import re

PROJECT = Path(__file__).resolve().parents[1]
PREVIOUS = PROJECT / "reports/github_updates/who_outcome_review_20261118"
STAGE = PROJECT / "reports/github_updates/who_independent_nomination_20261118"
PARENT = "f5e4f18dc0c6543a51062e8bf69f91f4b8af9e1a"
PREFIX = "research_updates/20261118_who_independent_nomination/"
BRANCH = "codex/trail-raw148-research-20261116"
REPO = "https://github.com/Neotheonevd/corex-rsi"
REPORT = "reports/WhoWhen_独立提名与责任定位_20261118.txt"
NEXT = "reports/NEXT_WHO_NOMINATION_RESEARCH_20261118.json"
STUDIES = ("independent_nomination", "review_substitution", "responsibility_location")
COMMON = ("PROTOCOL", "PROTOCOL_FROZEN", "PUBLIC_COHORT", "PREDICTIONS", "PREDICTIONS_FROZEN",
          "OFFLINE_AUDIT", "SCORES", "DONE")
EXTRA = {"independent_nomination": (), "review_substitution": ("PLANS", "PLANS_FROZEN"),
         "responsibility_location": ("TRAINED_COMPONENT",)}
RAW_KEYS = {"messages", "history", "api_key", "wire_response_file", "consumer_quote", "producer_quote",
            "mistake_reason", "mistake_agent", "mistake_step", "prompt", "completion", "authorization"}
TOKEN = re.compile(r"sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{24,}|github_pat_[A-Za-z0-9_]{20,}")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(name, value):
    (STAGE / name).write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def blob(content):
    data = content.encode("utf-8")
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def inspect_keys(value):
    if isinstance(value, list):
        for item in value:
            inspect_keys(item)
    elif isinstance(value, dict):
        assert RAW_KEYS.isdisjoint(value), RAW_KEYS.intersection(value)
        for item in value.values():
            inspect_keys(item)


def source_files():
    paths = [PROJECT / REPORT, PROJECT / NEXT, Path(__file__).resolve()]
    for name in STUDIES:
        code = PROJECT / "worktrees/followup_20261111/v28_upgrade"
        paths.extend((code / f"draft_rsi/{name}.py", code / f"tests/test_{name}.py"))
        scripts = PROJECT / "scripts" / f"who_{name}_20261118"
        paths.extend((scripts / "study.py", scripts / "score.py"))
        run = PROJECT / f"runs/who_{name}184_20261118_01"
        done = load(run / "DONE.json")
        score = load(run / "SCORES.json")
        audit = load(run / "OFFLINE_AUDIT.json")
        assert done["passed"] and score["passed"] and audit["passed"]
        assert done["score_sha256"] == sha(run / "SCORES.json")
        assert done["audit_sha256"] == score["audit_sha256"] == sha(run / "OFFLINE_AUDIT.json")
        assert score["predictions_sha256"] == audit["predictions_sha256"] == sha(run / "PREDICTIONS.json")
        assert score["protocol_sha256"] == audit["protocol_sha256"] == sha(run / "PROTOCOL.json")
        assert score["new_calls"] == 0 and len(score["per_case"]) == 184
        assert len({r["case"] for r in score["per_case"]}) == 184
        paths.extend(run / f"{n}.json" for n in (*COMMON, *EXTRA[name]))
        if name == "independent_nomination":
            records = sorted((run / "choices").glob("*/PRE_WITNESS.json"))
            assert len(records) == 184
            paths.extend(records)
        if name == "review_substitution":
            records = sorted((run / "choices").glob("*/BEFORE_SECOND.json"))
            assert len(records) == 180
            paths.extend(records)
    return paths


def prepare():
    STAGE.mkdir(parents=True, exist_ok=True)
    parent = load(PREVIOUS / "COMMIT.json")
    tree = load(PREVIOUS / "REMOTE_TREE.json")
    old_proof = load(PREVIOUS / "UPLOAD_VERIFIED.json")
    assert parent["sha"] == old_proof["commit"] == PARENT and old_proof["passed"]
    assert tree["sha"] == parent["tree"]["sha"] == old_proof["tree"] and not tree["truncated"]
    assert not any(v["path"].startswith(PREFIX) for v in tree["tree"])
    paths = source_files()
    assert len(paths) == len(set(paths))
    payload = []
    for file in sorted(paths):
        content = file.read_bytes().decode("utf-8")
        assert not TOKEN.search(content), file.name
        if file.suffix == ".json":
            inspect_keys(json.loads(content.lstrip("\ufeff")))
        payload.append(dict(path=PREFIX + file.relative_to(PROJECT).as_posix(), mode="100644", type="blob", content=content))
    additions = {p["path"]: blob(p["content"]) for p in payload}
    summary = load(PROJECT / NEXT)
    for name in STUDIES:
        item = summary[name]
        assert item["joint"] == load(PROJECT/item["run"]/"SCORES.json")["summary"]["all"]["arms"]["full"]["joint"]
    body = load(PREVIOUS / "PR.json")["body"]
    base = REPO + "/blob/" + BRANCH + "/" + PREFIX
    introduction = ("Who&When 最近的 184 条公开轨迹对照中，独立读全轨迹让正确候选覆盖从 99 条增至 109 条。"
                    "新增的 10 条中最终采纳对了 1 条。独立提名、按裁决分支替换、按原文重定位的联合正确数分别为 "
                    "69、72、71，原终局裁决为 73。三组均使用已归档的真实模型回执，新增 API 调用为零。\n\n"
                    f"[独立提名与责任定位报告]({base}{REPORT}) · [逐例责任定位评分]({base}{summary['responsibility_location']['run']}/SCORES.json)"
                    f" · [独立提名逐例评分]({base}{summary['independent_nomination']['run']}/SCORES.json)\n\n")
    (STAGE / "PR_BODY.txt").write_bytes((introduction + body.strip() + "\n").encode("utf-8"))
    save("PARENT_COMMIT.json", parent)
    save("PARENT_TREE.json", tree)
    save("EXPECTED.json", dict(parent=PARENT, base_tree=tree["sha"], files=additions,
                               parent_pr_body_sha256=hashlib.sha256(body.encode("utf-8")).hexdigest()))
    save("TREE_INPUT.json", dict(base_tree=tree["sha"], tree=payload))
    print(json.dumps(dict(parent=PARENT, added=len(additions), credential_and_raw_field_scan=True)))


def leaves(tree):
    assert not tree["truncated"]
    return {v["path"]: (v["mode"], v["type"], v["sha"]) for v in tree["tree"] if v["type"] != "tree"}


def verify():
    expected = load(STAGE / "EXPECTED.json")
    before = load(STAGE / "PARENT_TREE.json")
    after = load(STAGE / "REMOTE_TREE.json")
    commit = load(STAGE / "COMMIT.json")
    pr = load(STAGE / "PR.json")
    assert [p["sha"] for p in commit["parents"]] == [PARENT]
    assert commit["tree"]["sha"] == after["sha"] and expected["base_tree"] == before["sha"]
    assert pr["headRefOid"] == commit["sha"] and pr["headRefName"] == BRANCH and pr["baseRefName"] == "main"
    assert pr["url"] == REPO + "/pull/1" and pr["state"] == "OPEN" and pr["isDraft"]
    assert pr["body"].replace("\r\n", "\n").strip() == (STAGE/"PR_BODY.txt").read_text(encoding="utf-8").strip()
    old, new = leaves(before), leaves(after)
    appended = {k: ("100644", "blob", h) for k, h in expected["files"].items()}
    assert set(old).isdisjoint(appended) and new == old | appended
    proof = dict(passed=True, commit=commit["sha"], tree=after["sha"], pr=pr["url"], new_files=len(appended),
                 inherited_leaves_unchanged=len(old), parent=PARENT, branch=BRANCH)
    save("UPLOAD_VERIFIED.json", proof)
    print(json.dumps(proof))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "verify"))
    (prepare if parser.parse_args().phase == "prepare" else verify)()
