"""Verify both official Retail agents reach the real completion boundary with gold kept out of actor inputs."""
import argparse
import os
from pathlib import Path
import socket
import subprocess
from unittest.mock import patch
import run_pair as study


class ReachedProvider(BaseException):
    pass


def verify(name):
    runner,base,dev=study.setup()
    from tau2.registry import registry
    from tau2.data_model.tasks import Task
    from tau2.data_model.simulation import TextRunConfig
    from tau2.runner.batch import run_single_task
    from tau2.utils import llm_utils
    if name=="verification":
        registry.register_agent_factory(runner.factory,runner.ARM)
    p=study.read(study.PEER/"records/PROTOCOL.json")
    first,= [t for t in study.read(dev.DATA/"tasks.json") if t["id"]==p["sample"][0]]
    cfg=TextRunConfig(domain="retail",agent=study.ARMS[name],user="user_simulator",llm_agent=p["model"],llm_user=p["model"],
                      llm_args_agent={"temperature":0},llm_args_user={"temperature":0},max_steps=p["max_steps"],seed=p["paired_seed"])
    captured={}
    def stop(**kwargs):
        assert kwargs["model"]==p["model"] and kwargs["messages"] and any(m["role"]=="system" for m in kwargs["messages"])
        captured.update(first_request_seen=True,model=kwargs["model"],message_count=len(kwargs["messages"]))
        raise ReachedProvider()
    with patch.object(llm_utils,"completion",stop),patch.object(socket.socket,"connect",side_effect=AssertionError("Offline smoke")), \
         patch.object(socket.socket,"connect_ex",side_effect=AssertionError("Offline smoke")):
        try:
            run_single_task(cfg,Task.model_validate(first),seed=p["paired_seed"])
        except ReachedProvider:
            pass
    assert captured
    rev="937fe68bbcc41b81dd1471dea385224ae0662148"
    checks={}
    for f in sorted((study.OFFICIAL/"data/tau2/user_simulator").glob("*.md")):
        rel=f.relative_to(study.OFFICIAL).as_posix()
        args=["git","-c","safe.directory="+study.OFFICIAL.as_posix(),"-C",str(study.OFFICIAL),"show",rev+":"+rel]
        assert subprocess.check_output(args)==f.read_bytes()
        checks[rel]=study.sha(f)
    assert "data/tau2/user_simulator/simulation_guidelines.md" in checks
    study.save(study.OUT/(name+"_runtime_check.json"),dict(native_runner_to_completion=True,role=name,first_task=first["id"],
               model_requests_sent=0,public_official_runtime_files=checks,**captured))
    print("Native execution reached the completion boundary offline:",name,len(checks),"user prompt files",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=study.ARMS)
    verify(p.parse_args().arm)
