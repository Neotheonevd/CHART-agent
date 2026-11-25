"""Durable local artifact writes; retries are LOCAL I/O only, never HTTP."""
import json
import os
from pathlib import Path
import time
import uuid


def durable_save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.pending')
    data=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False).encode('utf-8')
    with temporary.open('xb') as stream:
        stream.write(data);stream.flush();os.fsync(stream.fileno())
    for attempt in range(9):
        try:os.replace(temporary,path);return
        except PermissionError:
            if attempt==8:raise
            time.sleep(min(0.01*(2**attempt),0.1))


def install_io_safety():
    """Install in the NEW experiment process only; no source/global OS patch."""
    import run_attribution as attribution
    import run_three_capability_trial as base
    import run_skill_stream as stream
    original=attribution.HTTPDiagnosisProvider
    class DurableHTTPProvider(original):
        def _persist(self):
            if self.journal_path is not None and not self.config.dry_run:
                durable_save(self.journal_path,self.accounting())
    # The HTTP generate/prepare implementation is inherited unchanged.
    attribution.HTTPDiagnosisProvider=DurableHTTPProvider
    for module in (attribution,base,base.transport,base.transport.transport):module.save=durable_save
    class Guard(stream.StreamGate):
        def generate(self,*args,**kwargs):
            try:return super().generate(*args,**kwargs)
            except OSError:
                self.stop=True
                raise  # A journal fault must not become an LLM retry/correction.
    return Guard
