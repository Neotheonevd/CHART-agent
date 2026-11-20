"""Exercise the positive native commitment path with conspicuously synthetic votes."""
import json
import socket
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/who_decisive_pair_20261118'))
import preflight as pre
import candidate


def quote(text):
    # These fixtures verify addresses and host behavior only.
    return text.strip()[:54] if isinstance(text,str) and len(text.strip())>=4 else None


class Mechanical(pre.FixtureGate):
    def generate(self,folder,request,output=2048):
        if folder.name=='before':
            raw=super().generate(folder,request,output)
            self.alternative=raw.get('alternative_step')
            self.possible=False
            return raw
        payload=json.loads(request['messages'][-1]['content'])
        windows=payload['source_windows']
        side=next(k for k,v in payload['candidate_steps'].items() if v==self.alternative)
        role=folder.name
        reply={'A':{'effect':'unknown'},'B':{'effect':'unknown'}}
        if role=='judge':
            actions=[k for k,s in windows.items() if s['step']==self.alternative and quote(s['text'])]
            uses=[k for k,s in windows.items() if s['step']>=self.alternative and quote(s['text'])]
            terminal=payload['terminal_observations']
            direct=set(payload['directed_reads'])
            path=next(((a,u,e) for a in actions for u in uses for e in terminal
                if windows[u]['step']<=windows[e]['step'] and quote(windows[e]['text']) and direct.intersection((a,u,e))),None)
            req=quote(payload['task'])
            if path and req:
                a,u,e=path
                reply[side]=dict(effect='sufficient',action=[a,quote(windows[a]['text'])],requirement=['task',req],
                    use=[u,quote(windows[u]['text'])],outcome=[e,quote(windows[e]['text'])],other=None,
                    repair='Synthetic test of source binding and control flow.')
                self.possible=True
        else:
            assert role=='after'
            if self.possible:
                graph=payload['verified_evidence'][side]
                assert graph is not None
                reply[side]=dict(effect=graph['effect'],action=graph['action'],outcome=graph['outcome'],
                    reason='Synthetic source-binding fixture, never an attribution prediction.')
        return reply


def main():
    audit,rows=pre.source_inputs()
    sealed=ROOT/'runs/who_decisive_pair_preflight184_20261118_01'
    initial=pre.load(sealed/'RESULT.json')
    assert initial['passed'] and all(pre.sha(pre.HERE/p)==h for p,h in initial['code'].items())
    provider=pre.A.build().HTTPDiagnosisProvider(pre.A.HTTPConfig(max_output_tokens=2048))
    records=[]
    with tempfile.TemporaryDirectory(dir=ROOT/'runs') as tmp, ExitStack() as guard:
        for name in ('connect','connect_ex'):
            guard.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('No network in fixture')))
        for row in rows:
            if row['invalid_frozen_seed']:
                continue
            case=row['case']; base=pre.PARENT/'cases'/case
            g=Mechanical(base/'parent',case,audit,provider)
            result=candidate.solve(Path(tmp)/case,{'case':case},pre.load(base/'PUBLIC.json'),pre.load(base/'SEED.json'),g)
            status=result['status']
            if g.possible:
                assert status in ('committed','unregistered_candidate','unregistered_quote','checkpoint_rejected'),status
            if status=='committed':
                assert result['decision']['step']==g.alternative
            records.append(dict(case=case,mechanically_bindable=g.possible,native_status=status))
    counts=Counter(r['native_status'] for r in records)
    assert counts['committed']>0
    result=dict(passed=True,n=184,executable_frozen_seeds=len(records),new_model_calls=0,measured_accuracy=None,
        real_source_pairs=initial['actual_new_reader_requests'],fixture_bindable=sum(r['mechanically_bindable'] for r in records),
        status_counts=dict(counts),native_commitments=counts['committed'],cases=records,
        prior_preflight_sha256=pre.sha(sealed/'RESULT.json'),code_sha256=pre.sha(Path(__file__)),
        scope='Synthetic, mechanically constructed positive votes on real public window shapes. Validates commit reachability and source binding. Never score these fixture outputs as benchmark decisions.')
    pre.save(ROOT/'reports/WHO_DECISIVE_NATIVE_COMMIT_FIXTURES_20261118.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='cases'}))


if __name__=='__main__':
    main()
