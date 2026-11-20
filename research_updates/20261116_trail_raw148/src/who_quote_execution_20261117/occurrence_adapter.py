"""Run original state-flow and coverage routes with one final-input annotation."""
import sys
import json
from pathlib import Path
from contextlib import nullcontext
from unittest.mock import patch

OWN=Path(__file__).resolve().parent
sys.path.insert(0,str(OWN.parent/'who_coverage_route_20261117'))
from coverage_route import *
from study_coverage import complete_invalid,install
sys.path.insert(0,str(OWN.parent/'who_quote_occurrences_20261117'))
from occurrences import annotate

PARENT=ROOT/'runs/who_coverage_full184_20261117_01'
PREPARED=ROOT/'runs/who_quote_occurrence_preflight184_20261117_01'
ARMS={'route_parent':('route_off',False),'route_indexed':('route_off',True),
      'coverage_parent':('coverage',False),'coverage_indexed':('coverage',True)}
STAGES=('before','judge','after')


class KnownInvalid(Exception):pass
class NeedChangedResponse(Exception):pass


class IndexedCase(flow.StateFlowCase):
    def review(self,folder,packet,receipt):
        return super().review(folder,annotate(packet),receipt)


def solve_variant(folder,row,public,seed,gate,arm):
    parent,indexed=ARMS[arm]
    with patch.object(flow,'StateFlowCase',IndexedCase) if indexed else nullcontext():
        return solve_route(folder,row,public,seed,gate,parent=='coverage')


def parent_bank(rt):
    for name,pin in load(PARENT/'FROZEN.json').items():assert sha(PARENT/name)==pin
    audit=load(PARENT/'OFFLINE_AUDIT.json');assert audit['passed'] and sha(PARENT/'PREDICTIONS.json')==audit['prediction_sha256']
    for rel,pin in load(PARENT/'PROTOCOL.json')['code'].items():assert sha(ROOT/rel)==pin
    bank={};pins={};slots={}
    for relative,entry in audit['requests'].items():
        case,parent,stage=Path(relative).parts[-3:];origin=Path(entry['origin']).resolve()
        assert origin.is_relative_to(ROOT/'runs')
        req=load(origin/'REQUEST.json');journal=load(origin/'api.json');receipt=journal['receipts'][0]
        assert journal['calls']==len(journal['receipts'])==1 and receipt['status']=='COMPLETE' and not journal['unknown_reserved_tokens']
        assert not receipt.get('budget_overrun')
        key=digest(rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048)).prepare(req)[0])
        assert key==entry['request_hash']==receipt['request_hash']
        wire=origin/receipt['wire_response_file'];assert sha(wire)==receipt['response_sha256']
        response=load(wire);assert response['usage']==receipt['usage'] and receipt['usage']['total_tokens']==entry['tokens']
        invalid=receipt.get('output_valid') is False
        if invalid:
            assert not (origin/'RESULT.json').exists()
            try:json.loads(response['choices'][0]['message']['content'])
            except json.JSONDecodeError:raw=None
            else:raise AssertionError('Invalid source is parseable')
        else:
            raw=load(origin/'RESULT.json');assert digest(raw)==receipt['parsed_response_hash']
            assert raw==json.loads(response['choices'][0]['message']['content'])
        value=(raw,entry['tokens'],str(origin))
        if key in bank:assert bank[key]==value
        bank[key]=value;slots[case+'/'+parent+'/'+stage]=key
        for path in (origin/'REQUEST.json',origin/'api.json',wire,origin/'RESULT.json'):
            if path.exists():pins[str(path.relative_to(ROOT))]=sha(path)
    assert len(slots)==audit['exact_requests_checked']
    return bank,slots,pins


def expected_slots(rt,parents):
    p=load(PREPARED/'PROTOCOL.json');assert sha(PREPARED/'PROTOCOL.json')==load(PREPARED/'PROTOCOL_FROZEN.json')['sha256']
    for rel,pin in p['code'].items():assert sha(ROOT/rel)==pin
    assert sha(PREPARED/'COHORT.json')==p['cohort_sha256']
    assert sha(PREPARED/'PARENT_FILE_PINS.json')==p['parent_pins_sha256']
    for rel,pin in load(PREPARED/'PARENT_FILE_PINS.json').items():assert sha(ROOT/rel)==pin
    requests={};mapping={}
    for row in load(PREPARED/'COHORT.json'):
        for arm,(parent,indexed) in ARMS.items():
            for stage in STAGES:
                prior=parents.get(row['case']+'/'+parent+'/'+stage)
                if prior is None:continue
                expected=prior;entry=row['parents'][parent]
                if indexed and stage=='after' and entry['changed']:
                    name=entry['candidate_request_hash']+'.json';file=PREPARED/'requests'/name
                    assert sha(file)==p['request_pins'][name];request=load(file)
                    assert digest(request)==entry['candidate_request_hash']
                    expected=digest(rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048)).prepare(request)[0])
                    requests[expected]=request
                mapping[row['case']+'/'+arm+'/'+stage]=expected
    assert len(requests)==p['unique_changed_requests']==16
    return mapping,requests


class BoundaryGate:
    def __init__(self,rt,inner,manifest):self.rt,self.inner,self.manifest=rt,inner,manifest
    def generate(self,folder,request,output=2048):
        assert output==2048
        slot='/'.join(folder.parts[-3:]);key=digest(self.rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=output)).prepare(request)[0])
        assert self.manifest['slots'].get(slot)==key,'Unscheduled request; no fallback or dispatch'
        if key not in self.manifest['new_request_hashes']:
            assert key in self.inner.bank or key in self.inner.invalid_bank,'Missing COMPLETE prefix'
        return self.inner.generate(folder,request,output=output)
    def accounting(self,folder):return self.inner.accounting(folder)


def comparable_result(value):
    return {k:v for k,v in value.items() if k not in ('valid','charges','error_type')}
