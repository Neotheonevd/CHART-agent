"""Initialize new independent four-cell runs for each registered source length."""
import argparse
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import matched

study=matched.study


def prepare(release,work,kit):
    matched.ROOT_OUT=work/"experiment"
    study.MASK=work/"masked"
    for name in ("PROTOCOL.json","PROTOCOL_FROZEN.json","EVIDENCE_INDEX.json"):
        study.write(matched.ROOT_OUT/name,study.read(release/name))
    for width in matched.WIDTHS:
        for name in ("PROTOCOL.json","PROTOCOL_FROZEN.json","REQUESTS.json"):
            study.write(matched.ROOT_OUT/width/name,study.read(release/width/name))
    masked={c:dict(v,reference_task_answer="") for c,v in study.read(kit/"inputs/public.json").items()}
    study.write(study.MASK/"inputs/public.json",masked)
    study.write(study.MASK/"inputs/cohort.json",study.read(kit/"inputs/cohort.json"))
    for width in matched.WIDTHS:
        matched.attach(width)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("init","live","replay","score"))
    cli.add_argument("--release",type=Path,default=HERE.parent)
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--kit",type=Path,required=True)
    cli.add_argument("--atap",type=Path,required=True)
    cli.add_argument("--dataset",type=Path,required=True)
    cli.add_argument("--width",choices=matched.WIDTHS)
    cli.add_argument("--workers",type=int,default=6,choices=range(1,17))
    cli.add_argument("--settings",type=Path)
    a=cli.parse_args()
    release,work=a.release.resolve(),a.work.resolve()
    if release==work or release==work/"experiment":
        cli.error("Choose a separate work directory for an independent run")
    study.KIT,study.UP,study.DATA=a.kit.resolve(),a.atap.resolve(),a.dataset.resolve()
    prepare(release,work,study.KIT)
    if a.stage=="init":
        print("Two evidence widths and 184 masked trajectories verified.")
    elif a.stage=="score":
        from verify_views import verify
        verify(matched.ROOT_OUT,study.KIT,study.UP,study.DATA,True)
    else:
        if not a.width:
            cli.error("Choose short or full for a single deployment or offline replay")
        if a.stage=="live":
            os.environ["COREX_ENV_FILE"]=str(a.settings.resolve() if a.settings else work/"environment-only")
        matched.attach(a.width)
        with matched.common_evidence(a.width):
            study.run(a.stage,a.workers)
