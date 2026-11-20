"""Use real proposer replies; exercise Reader/Judger boundaries offline with explicit fixtures."""
import argparse
import hashlib
import json
import socket
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import candidate
from candidate import adapter as A
import decision

ROOT = A.ROOT
PARENT = ROOT / 'runs/who_proposer_context184_20261117_01'
HERE = Path(__file__).resolve().parent
DEFAULT = ROOT / 'runs/who_decisive_pair_preflight184_20261118_01'
load, sha, save = A.load, A.sha, A.save


def source_inputs():
    audit = load(PARENT / 'OFFLINE_AUDIT.json')
    p = load(PARENT / 'PROTOCOL.json')
    assert audit['passed'] and not audit['unknown'] and audit['predictions_sha256'] == sha(PARENT / 'PREDICTIONS.json')
    for path, pin in p['code'].items():
        assert sha(ROOT / path) == pin
    for name, pin in p['frozen_files'].items():
        assert sha(PARENT / name) == pin
    return audit,load(PARENT / 'COHORT.json')


class FixtureGate:
    def __init__(self, folder, case, audit, provider):
        self.folder, self.case, self.audit, self.provider = folder, case, audit, provider
        self.next_stage = 0
        self.spent = 0
        self.order = None
        self.reader_hash = None
        self.judge_fixture_hash = None
        self.new_windows = 0
        self.terminal_windows = 0
        self.retained_prefix = None
        self.reserves = []

    def generate(self, folder, request, output=2048):
        stage = folder.name
        assert stage == ('before','judge','after')[self.next_stage] and output==2048
        self.next_stage += 1
        body, reserve = self.provider.prepare(request)
        A.reject_gold(json.loads(request['messages'][-1]['content']))
        self.reserves.append(reserve)
        assert self.spent + reserve <= 200000
        if stage == 'before':
            proof = self.audit['requests'][self.case + '/parent/before']
            assert A.digest(body) == proof['request_hash']
            origin = Path(proof['origin'])
            ledger = load(origin / 'api.json')
            receipt, = ledger['receipts']
            wire_path = origin / receipt['wire_response_file']
            assert receipt['status']=='COMPLETE' and sha(wire_path)==receipt['response_sha256']
            wire=load(wire_path)
            assert wire['model']=='deepseek-flash' and wire['usage']['total_tokens']==proof['tokens']
            assert load(self.folder / 'before/REQUEST.json') == request
            raw = json.loads(wire['choices'][0]['message']['content'])
            assert raw == load(self.folder / 'before/RESULT.json') and A.digest(raw)==receipt['parsed_response_hash']
            self.retained_prefix = proof['request_hash']
            self.spent += proof['tokens']
            return raw
        data = json.loads(request['messages'][-1]['content'])
        assert set(data) == ({'task','reference_task_answer','candidate_steps','source_windows','directed_reads','terminal_observations'}
                             | ({'verified_evidence'} if stage=='after' else set()))
        assert set(data['candidate_steps'])=={'A','B'}
        if stage == 'judge':
            old = json.loads(load(self.folder / 'judge/REQUEST.json')['messages'][-1]['content'])
            common = old['common_sources']
            directed, = old['read_groups'].values()
            expected = {(x['step'],x['speaker'],x['text']) for x in [*common.values(), *directed.values()]}
            actual = {(x['step'],x['speaker'],x['text']) for x in data['source_windows'].values()}
            assert actual == expected
            assert set(old['candidate_steps'].values()) == set(data['candidate_steps'].values())
            assert data['task']==old['task'] and data['reference_task_answer']==old['reference_task_answer']
            self.order = data['candidate_steps']
            self.reader_hash = A.digest(body)
            self.new_windows = len(expected)
            self.terminal_windows = len(data['terminal_observations'])
            # For the Judger's dry run reserve the Reader's full output allowance
            # in addition to its prompt. Actual live dispatch checks the true usage.
            self.spent += reserve
        else:
            assert data['candidate_steps']==self.order and data['verified_evidence']=={'A':None,'B':None}
            self.judge_fixture_hash = A.digest(body)
        return {'A':{'effect':'unknown'},'B':{'effect':'unknown'}}


def main(out):
    audit,rows=source_inputs()
    provider=A.build().HTTPDiagnosisProvider(A.HTTPConfig(max_output_tokens=2048))
    assert len(rows)==184 and out.resolve().is_relative_to(ROOT / 'runs')
    out.mkdir(parents=True,exist_ok=False)
    pins={x.name:sha(x) for x in HERE.glob('*.py')}
    protocol=dict(n=184, source_audit=sha(PARENT/'OFFLINE_AUDIT.json'), code=pins,
                  stages=['unchanged archived proposer','symmetric Reader','symmetric Judger'],
                  permissions='Identical original trace windows and two directed reads. Drop role-revealing incumbent rationale and challenger hypothesis in both new prompts. Read-source visibility can still hint at original roles.',
                  cases='One invalid seed retains its original unresolved status; all executable cases included.',
                  fixture='Explicit unknown/unknown for new Reader/Judger slots, solely to test execution. No candidate scores or paid calls.',
                  resource='Three post-seed slots; output2048; 200000 per case. Both new requests always checked with the native provider. Future live Judges must be budget-checked again with their real Reader graphs.')
    save(out/'PROTOCOL.json',protocol)
    records=[]
    with tempfile.TemporaryDirectory(dir=ROOT/'runs') as tmp,ExitStack() as stack:
        for name in ('connect','connect_ex'):
            stack.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('Offline preflight')))
        for row in rows:
            case=row['case']
            folder=PARENT/'cases'/case
            assert sha(folder/'PUBLIC.json')==row['public_sha256'] and sha(folder/'SEED.json')==row['seed_sha256']
            if row['invalid_frozen_seed']:
                records.append(dict(case=case,status='frozen_invalid_seed',stages=0))
                continue
            gate=FixtureGate(folder/'parent',case,audit,provider)
            result=candidate.solve(Path(tmp)/case,row,load(folder/'PUBLIC.json'),load(folder/'SEED.json'),gate)
            assert gate.next_stage in (1,3)
            assert result['decision']==load(folder/'SEED.json')
            if gate.next_stage==3:
                assert result['status']=='unresolved' and gate.reader_hash and gate.judge_fixture_hash
            records.append(dict(case=case,status=result['status'],stages=gate.next_stage,
                unchanged_proposer=gate.retained_prefix, reader_sha256=gate.reader_hash, fixture_judge_sha256=gate.judge_fixture_hash,
                reservations=gate.reserves, candidate_slots=gate.order, distinct_source_windows=gate.new_windows,
                terminal_windows=gate.terminal_windows))
    save(out/'ROWS.json',records)
    result=dict(passed=True,n=184,new_calls=0, accuracy_measured=False,
                real_proposers=sum(x['stages']>0 for x in records), actual_new_reader_requests=sum(x['stages']==3 for x in records),
                statuses=dict(Counter(x['status'] for x in records)), future_live_max_new_calls=2*sum(x['stages']==3 for x in records),
                code=pins, protocol_sha256=sha(out/'PROTOCOL.json'),rows_sha256=sha(out/'ROWS.json'))
    save(out/'RESULT.json',result)
    print(json.dumps(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=DEFAULT)
    main(parser.parse_args().out.resolve())
