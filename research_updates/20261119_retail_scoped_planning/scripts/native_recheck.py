"""Replay each completed arm through Tau's real simulator and grader with network sockets blocked."""
import argparse
import atexit
from contextlib import contextmanager
import socket
from unittest.mock import patch

import study
from offline_replay import release_idle_clients


@contextmanager
def offline_runtime():
    hooks=[]
    register=atexit.register
    def observe(fn,*args,**kw):
        if (getattr(fn,"__module__","")=="litellm.llms.custom_httpx.async_client_cleanup" and
                getattr(fn,"__qualname__","").endswith("cleanup_wrapper")):
            hooks.append(fn)
        return register(fn,*args,**kw)
    with patch.object(socket.socket,"connect",side_effect=AssertionError("Native audit has no network")), \
         patch.object(socket.socket,"connect_ex",side_effect=AssertionError("Native audit has no network")),patch.object(atexit,"register",observe):
        try:
            yield
        finally:
            release_idle_clients(hooks)


def replay(cohort):
    p=study.plan()
    sealed=study.store.read(study.OUT/cohort/"SEALED.json")
    with offline_runtime():
        study.initialize(p,cohort,True)
        ids=p["cohorts"][cohort]
        for i,c in enumerate(ids,1):
            study.simulate(c)
            if i==1 or i%10==0 or i==len(ids):
                print("native offline",cohort,i,"/",len(ids),flush=True)
    arms=["stock"] if cohort=="fit" else study.ARMS
    hashes={f"{c}/{a}":study.store.sha(study.OUT/cohort/"cases"/c/a/"RESULT.json") for c in ids for a in arms}
    assert sealed==dict(protocol=study.store.sha(study.OUT/"PROTOCOL.json"),cases=hashes)
    study.store.save(study.OUT/cohort/"REPLAYED.json",sealed)
    print("verified",len(hashes),"native episodes",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cohort",choices=("fit","validation","test_A","test_B"))
    replay(cli.parse_args().cohort)
