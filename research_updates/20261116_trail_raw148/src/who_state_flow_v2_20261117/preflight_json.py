"""Compare canonical serialized records: Python tuples persist as JSON arrays."""
import tempfile
from study_flow import *


def check(out):
    p,rows=verify(out);rt=build();bank,_=recovery_cache(rt)
    def forbidden(self,request):raise AssertionError('No network allowed in replay')
    rt.HTTPDiagnosisProvider.generate=forbidden
    expected=load(RECOVERY/'PREDICTIONS.json');checked=0
    with tempfile.TemporaryDirectory(dir=ROOT/'runs') as tmp:
        gate=rt.StrictGate(Path(tmp));gate.bank=bank
        for row in rows[:4]:
            folder=out/'cases'/row['case'];public=load(folder/'PUBLIC.json');seed=load(folder/'SEED.json')
            budget=CaseBudget(rt,gate)
            result=solve(Path(tmp)/row['case'],row,public,seed,budget,True)
            original={k:v for k,v in expected[row['case']]['full'].items() if k not in ('charges','valid')}
            assert canonical(result)==canonical(original),'Serialized algorithm result differs'
            assert len(budget.charges)==3 and budget.tokens>0
            checked+=len(budget.charges)
        assert gate.calls==0
    report=dict(passed=True,exact_complete_requests=checked,exact_full_case_results=4,new_model_calls=0,
                comparison='Canonical JSON including every decision, source, status, read, trial observation and policy hash. In-memory tuple/list differences normalize only by JSON serialization.',
                checker_sha256=sha(Path(__file__)),frozen_inference_code_unchanged=True)
    save(out/'RECOVERY_PREFLIGHT.json',report);print(json.dumps(report))


if __name__=='__main__':check(Path(sys.argv[1]).resolve())
