"""Prepare, deploy, replay and grade a new, answer-hidden Who&When parent/candidate pair."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
ARMS = ("F_parent", "F_linked")


def read(path):
    return json.loads(path.read_bytes())


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment(root, kit, settings):
    env = os.environ.copy()
    env.update(COREX_COVERAGE_OUT=str(root/"experiment"), COREX_HIDDEN_OUT=str(root/"reference"),
               COREX_WHO_KIT=str(kit), COREX_WHO_PRIOR_SCRIPTS=str(HERE/"support"))
    if settings:
        if not settings.is_file():
            raise FileNotFoundError(settings)
        env["COREX_ENV_FILE"] = str(settings.resolve())
    else:
        # A launch without a settings file reads its key from the caller's environment.
        env["COREX_ENV_FILE"] = str(root/"environment-credentials-only")
    return env


def invoke(name, arguments, env):
    subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/name),*map(str,arguments)],env=env,check=True)


def release_binding(release, kit):
    manifest = read(release/"FROZEN.json")
    for name, expected in manifest["kit"].items():
        if fingerprint(kit/name) != expected:
            raise ValueError(f"The supplied attribution kit differs: {name}")
    binding = {name:fingerprint(release/name) for name in ("PROTOCOL.json","PROTOCOL_FROZEN.json",
               "ADMISSION_AMENDMENT.json","OBSERVER_CORRECTION.json")}
    if any(manifest["files"][n] != h for n,h in binding.items()):
        raise ValueError("The experiment protocol differs from the release")
    return binding


def setup(release, kit, work, binding):
    work.mkdir(parents=True,exist_ok=True)
    state = work/"state"
    if not state.exists():
        with TemporaryDirectory(dir=work) as tmp:
            staging = Path(tmp)/"state"
            staging.mkdir()
            env = environment(staging,kit,None)
            invoke("study.py",["init-fresh","--release",release,"--previous-protocol",release/"prior"],env)
            for n in ("ADMISSION_AMENDMENT.json","OBSERVER_CORRECTION.json"):
                copyfile(release/n,staging/"experiment"/n)
            (staging/"release.json").write_bytes(json.dumps(binding,sort_keys=True).encode())
            try:
                staging.rename(state)
            except OSError:
                if not state.is_dir():
                    raise
    if read(state/"release.json") != binding or any(fingerprint(state/"experiment"/n) != h for n,h in binding.items()):
        raise ValueError("This work directory was initialized for different inputs")
    return state


def score(kit, state):
    sys.path.insert(0,str(kit))
    from execution import seal
    from grading import grade_decisions, paired
    records = {}
    cohort = read(kit/"inputs/cohort.json")
    for arm in ARMS:
        path = state/"experiment"/"cells"/arm
        manifest = read(path/"SEALED.json")
        rows = read(path/"CASES.json")
        if fingerprint(path/"CASES.json") != manifest["CASES.json"] or [r["case"] for r in rows] != [r["case"] for r in cohort]:
            raise ValueError(f"Incomplete or modified pair: {arm}")
        target = state/"grades"/arm
        target.mkdir(parents=True,exist_ok=True)
        seal(target/"predictions.json",[dict(case=r["case"],decision=r["final"]) for r in rows])
        records[arm] = grade_decisions(kit,target,cohort,{r["case"]:r["final"] for r in rows})
    counts = {a:records[a]["groups"] for a in ARMS}
    comparison = paired(cohort,records[ARMS[0]],records[ARMS[1]])
    seal(state/"grades"/"pair.json",dict(groups=counts,paired=comparison))
    print("Official joint", {a:counts[a]["all"]["official_text"]["joint"] for a in ARMS}, "/184")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("init","live","replay","score"))
    cli.add_argument("--kit",type=Path,required=True,help="Extracted WhoWhen-reproduce directory containing execution.py")
    cli.add_argument("--work",type=Path,required=True,help="Dedicated directory for this independent draw")
    cli.add_argument("--settings",type=Path,help="Optional local DeepSeek settings file, used only for live deployment")
    args = cli.parse_args()
    release, kit, work = HERE.parent,args.kit.resolve(),args.work.resolve()
    state = setup(release,kit,work,release_binding(release,kit))
    if args.action == "init":
        print("184 redacted inputs ready. Prospective pair uses a separate response bank.", flush=True)
    elif args.action == "score":
        score(kit,state)
    else:
        env = environment(state,kit,args.settings if args.action == "live" else None)
        for arm in ARMS:
            invoke("observed.py",[args.action,"--cell",arm],env)


if __name__ == "__main__":
    main()
