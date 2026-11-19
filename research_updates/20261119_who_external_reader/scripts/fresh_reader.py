"""Run a new registered native-reader comparison in a separate work directory."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import external as study


def init(release, kit, work):
    protocol=study.read(release/"PROTOCOL.json")
    assert study.checksum((release/"PROTOCOL.json").read_bytes()) == study.read(release/"PROTOCOL_FROZEN.json")["sha256"]
    assert study.checksum((HERE/"external.py").read_bytes()) == protocol["code"]
    assert study.native_sources() == protocol["source_files"]
    assert study.checksum((kit/"inputs/cohort.json").read_bytes()) == protocol["cohort"]
    for name in ("PROTOCOL.json","PROTOCOL_FROZEN.json","REQUESTS.json"):
        study.write(work/"experiment"/name,study.read(release/name))
    masked={c:dict(v,reference_task_answer="") for c,v in study.read(kit/"inputs/public.json").items()}
    assert study.write(work/"masked/inputs/public.json",masked)==protocol["public"]
    assert study.write(work/"masked/inputs/cohort.json",study.read(kit/"inputs/cohort.json"))==protocol["cohort"]
    study.OUT=work/"experiment"
    study.MASK=work/"masked"
    study.KIT=kit
    assert study.verified()==protocol


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("init","live","replay","score"))
    cli.add_argument("--release",type=Path,default=HERE.parent)
    cli.add_argument("--kit",type=Path,required=True)
    cli.add_argument("--atap",type=Path,required=True)
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--dataset",type=Path,required=True,help="Official Who&When directory containing both splits")
    cli.add_argument("--settings",type=Path,help="Optional private DeepSeek .env, or use DEEPSEEK_API_KEY in the environment")
    cli.add_argument("--workers",type=int,choices=range(1,17),default=8)
    a=cli.parse_args()
    work=a.work.resolve()
    if work.resolve()==a.release.resolve():
        raise ValueError("Choose a distinct work directory for a new run")
    study.UP=a.atap.resolve()
    study.DATA=a.dataset.resolve()
    init(a.release.resolve(),a.kit.resolve(),work)
    if a.stage=="init":
        print("Frozen sources and 184 masked inputs verified.")
    elif a.stage in ("live","replay"):
        if a.stage=="live":
            os.environ["COREX_ENV_FILE"]=str(a.settings.resolve() if a.settings else work/"environment-only")
        study.run(a.stage,a.workers)
    else:
        subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/"score_results.py"),"--write",
                        "--release",str(study.OUT),"--kit",str(study.KIT),"--dataset",str(study.DATA),
                        "--atap",str(study.UP)],check=True)
        subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/"audit_wire.py"),"--work",str(study.OUT)],check=True)


if __name__=="__main__":
    main()
