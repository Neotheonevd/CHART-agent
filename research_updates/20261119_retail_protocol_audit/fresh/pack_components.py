"""Package the four matched-prefix runs for local offline replay together with the verification cohort ZIP."""
import os
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import run_pair as run


def pack():
    root=Path(os.environ.get("COREX_RETAIL_COMPONENTS",run.ROOT/"runs/tau2_retail_component_ablation_20261119_01")).resolve()
    summary=run.read(root/"COMPARISON.json")
    files=[root/name for name in ("COMPARISON.json","CASE_PATHS.json","PROTOCOL_FROZEN.json")]
    for arm in summary["results"]:
        folder=root/arm
        files.extend(folder/name for name in ("STARTED.json","BATCH_USAGE.json","LOGICAL_USAGE.json","RESULTS.json","CALLS_HASHED.json","OFFLINE_CHECK.json"))
        for i in run.read(folder/"RESULTS.json")["per_task"]:
            case=folder/"cases"/i["task"]
            files.extend(case/name for name in ("EXECUTION.json","RESULT.json","CALLS_HASHED.json","API_LEDGER.json"))
            for fee in run.read(case/"CALLS_HASHED.json"):
                if not fee["shared"]:
                    slot=case/"sdk"/f"{fee['ordinal']+1:03d}"
                    files.extend([slot/"request.json",slot/"response.json"])
    paths={f.relative_to(root).as_posix():f for f in files}
    target=root/"components_sdk_evidence.zip"
    if not target.exists():
        temp=target.with_suffix(".partial")
        with ZipFile(temp,"x") as archive:
            for key,f in sorted(paths.items()):
                entry=ZipInfo(key,(1980,1,1,0,0,0));entry.compress_type=ZIP_DEFLATED
                archive.writestr(entry,f.read_bytes())
        temp.rename(target)
    with ZipFile(target) as archive:
        assert archive.testzip() is None and sorted(archive.namelist())==sorted(paths)
        assert all(archive.read(key)==f.read_bytes() for key,f in paths.items())
    evidence=dict(bytes=target.stat().st_size,files=len(files),sha256=run.sha(target),cases=160,
                  new_calls=summary["distinct_new_provider_calls"],new_tokens=summary["new_reported_tokens"],
                  companion_verification_zip_sha256=run.read(run.OUT/"verification/LOCAL_EVIDENCE.json")["sha256"])
    run.save(root/"LOCAL_EVIDENCE.json",evidence)
    print("Checked",len(files),"members and",evidence["new_calls"],"new SDK replies",evidence["sha256"])


if __name__=="__main__":
    pack()
