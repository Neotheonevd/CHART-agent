"""Package only research source and typed policy coordinates for an independent clean deployment."""
import ast
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import re
import sys

from stock_replay import audit_exact
from protocol import HERE,HIST,ROOT,SHARED,OUT,load,original,save,verified
from trial import stock


def make():
    specification=verified()
    first=specification['cases'][0]; audit_exact(OUT/first['case']/'stock',first,'stock',specification['native'])
    official=HIST/'src/tau2_v012_40f46d35'; upstream=HIST/'src/ceri_upstream_clean_3166604_20261117'
    research={HIST/rel for rel in original.code_pins()}
    research.update((HIST/'src/tau2_chronological_offline_extension_20261118/study.py',HERE/'portable_case.py'))
    for module in list(sys.modules.values()):
        source=getattr(module,'__file__',None)
        if not source: continue
        f=Path(source).resolve()
        if f.suffix!='.py': continue
        if f.is_relative_to(HIST/'src') and not any(f.is_relative_to(d) for d in (official,upstream,HIST/'src/tau2_protocol_20261116')):
            research.add(f)
        if f.is_relative_to(ROOT/'scripts/telecom_learning_20261119') or (f.parent==HERE and f.name not in ('build_runtime.py',)):
            research.add(f)
    assert all(f.suffix=='.py' for f in research)
    code={f.relative_to(SHARED).as_posix():f.read_bytes().decode('utf8') for f in sorted(research)}
    from publish_transfer import SECRET
    assert all(not SECRET.search(source.encode()) for source in code.values())
    def public_files(base,names):
        files=sorted({f for pat in names for f in base.glob(pat) if f.is_file() and '__pycache__' not in f.parts})
        return {p.relative_to(base).as_posix():sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in files}
    public={'official':public_files(official,('src/tau2/**/*.py','data/tau2/domains/telecom/*.toml','data/tau2/domains/telecom/*.md',
                    'data/tau2/domains/telecom/tasks_small.json','data/tau2/user_simulator/*.md')),
            'ceri':public_files(upstream,('v28_upgrade/v28_rsi/**/*.py',))}
    # Keep only scalars and categorical features. Encode the one full sentence via a pinned source constant.
    state=load(OUT/'DEPLOYMENT_STATE.json'); fixed_file='v28_upgrade/v28_rsi/tau2_pending_blockers.py'
    fixed={n.value for n in ast.walk(ast.parse((upstream/fixed_file).read_text(encoding='utf8'))) if isinstance(n,ast.Constant) and isinstance(n.value,str)}
    vocab=set(); references=set()
    def encode(v):
        if isinstance(v,list): return [encode(x) for x in v]
        if isinstance(v,dict): return {k:encode(x) for k,x in v.items()}
        if isinstance(v,str):
            if re.fullmatch(r'[0-9a-f]{64}',v): return v
            if re.fullmatch(r'[a-z][a-z0-9_]{0,37}',v): vocab.add(v); return v
            assert v in fixed
            pin=sha256(v.encode()).hexdigest(); references.add(pin)
            return {'source_constant_sha256':pin}
        assert v is None or type(v) in (bool,int,float)
        return v
    recipe=encode(state)
    assert len(references)==1 and len(vocab)<100
    dependencies=('addict','deepdiff','fs','toml','docstring-parser','loguru','python-dotenv','numpy','pydantic','PyYAML','orjson','cloudpickle','pandas')
    save(OUT/'RERUN_INPUTS.json',dict(research_sources=code,external_source_sha256=public,
         deployment=recipe,source_constant_file=fixed_file,feature_vocabulary=sorted(vocab),
         dependencies={d:version(d) for d in dependencies},
         body='Only the exact deployment features and code are included. The official simulator files and upstream CERI sources come from the two pinned checkouts. The bundle has no test dialogues or API response bodies.'))
    print('Packed',len(code),'research source files and',len(vocab),'control vocabulary entries.',flush=True)


if __name__=='__main__': make()
