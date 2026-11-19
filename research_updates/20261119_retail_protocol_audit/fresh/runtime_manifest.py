"""Record versions used by the native text benchmark without exporting environment variables or credentials."""
from importlib import metadata
from collections import Counter
import argparse
import json
import platform
import socket
import sys
from unittest.mock import patch

import run_pair as run


def snapshot():
    run.setup()
    names = ("litellm", "openai", "pydantic", "pydantic-core", "httpx", "httpcore", "numpy", "pandas", "rich",
             "fastapi", "uvicorn", "typer", "python-dotenv", "tabulate", "loguru", "tenacity", "addict",
             "deepdiff", "docstring-parser", "toml", "pyyaml", "requests", "psutil")
    versions = {k:metadata.version(k) for k in names}
    assert versions["litellm"]=="1.81.11" and versions["pydantic"]=="2.13.5"
    assert sys.version_info[:2]==(3,12)
    files = {"tau2_pyproject_sha256":run.sha(run.OFFICIAL/"pyproject.toml"),
             "tau2_upstream_lock_sha256":run.sha(run.OFFICIAL/"uv.lock"),
             "official_source":run.verify()["upstream"]}
    run.save(run.OUT/"RUNTIME.json",dict(python=platform.python_version(),os=platform.system(),
             architecture=platform.machine(),dependencies=versions,upstream=files,
             note="These are the versions in this replication, including the provider client. The collaborator did not supply a complete runtime lock."))
    print("Recorded",len(versions),"installed text runtime dependencies.")


def request_settings():
    names=("model","temperature","max_tokens","timeout","num_retries","seed","api_base","extra_body")
    arms={}
    for arm, version in run.ARMS.items():
        expected=run.read(run.OUT/arm/"AUDIT.json")
        settings=Counter()
        root=run.OUT/arm/"full40"/version
        for p in sorted(root.glob("*/sdk/*/request.json")):
            raw=run.read(p)
            selected={k:raw["provider_fields"][k] for k in names if k in raw["provider_fields"]}
            settings[raw["role"],json.dumps(selected,sort_keys=True)]+=1
        assert sum(settings.values())==expected["calls"]
        arms[arm]=[dict(role=role,calls=number,settings=json.loads(params)) for (role,params),number in sorted(settings.items())]
    run.save(run.OUT/"MODEL_REQUEST_SETTINGS.json",dict(arms=arms,protocol=run.sha(run.OUT/"PROTOCOL.json"),
             source="Whitelisted settings from every SDK request after the evaluator's metering transformation."))
    print({k:[(r["role"],r["calls"],r["settings"].get("seed")) for r in v] for k,v in arms.items()})


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--requests",action="store_true")
    args=cli.parse_args()
    with patch.object(socket.socket,"connect",side_effect=AssertionError("Offline")), \
         patch.object(socket.socket,"connect_ex",side_effect=AssertionError("Offline")):
        request_settings() if args.requests else snapshot()
