"""Reconstruct the failed admission from exact request bodies and raw replies."""
from collections import Counter
from admit import *


def audit(out):
    p=load(out/'PROTOCOL.json');r=load(out/'ACCEPTANCE.json')
    assert digest(p)==load(out/'PROTOCOL_FROZEN.json')['sha256']
    for rel,pin in p['code'].items():assert sha(ROOT/rel)==pin
    for name,pin in p['files'].items():assert sha(out/name)==pin
    folder=out/'network';ledger=load(folder/'api.json');parts=sorted((folder/'calls').glob('call_*'));ids=set();tokens=0;roles=Counter()
    provider=EntityProvider(HTTPConfig(response_mode='native_message',max_output_tokens=4096))
    raw_replies=[]
    for part,receipt in zip(parts,ledger['receipts'],strict=True):
        request=load(part/'REQUEST.json');body,reservation=provider.prepare(request)
        assert digest(body)==receipt['request_hash'] and receipt['status']=='COMPLETE' and not receipt.get('budget_overrun')
        assert reservation==receipt['reserved_tokens'] and body['thinking']=={'type':'disabled'}
        wire=folder/receipt['wire_response_file'];assert sha(wire)==receipt['response_sha256']
        envelope=load(wire);raw=load(part/'RESULT.json');assert raw==envelope['choices'][0]['message'] and digest(raw)==receipt['parsed_response_hash']
        assert envelope['usage']==receipt['usage'] and envelope['id']==receipt['response_id'] and envelope['id'] not in ids
        ids.add(envelope['id']);tokens+=envelope['usage']['total_tokens'];roles[request['audit_role']]+=1
        raw_replies.append((request,json.loads(raw['content'])))
    def check(index,role,prompt,payload):
        request,raw=raw_replies[index]
        expected=dict(messages=wire_messages([N.messages.SystemMessage(role='system',content=prompt),N.messages.UserMessage(role='user',content=canonical(payload))]),audit_role=role)
        assert request==expected
        return raw
    packet=load(out/'PROPOSAL_PACKET.json');raw=check(0,'skill_propose',PROMPT,packet)
    assert raw==load(out/'RAW_CANDIDATE.json');skill=validate_skill(raw,packet['sources']);assert skill==load(out/'CANDIDATE.json')
    bad=[row for row in load(out/'DEVELOPMENT_GRID.json') if decide(skill,row['facts'])['action']!=row['expected_action']]
    assert not bad and r['development_grid']==dict(n=648,failed=0)
    cases=load(out/'NEW_ACCEPTANCE_CASES.json');facts_ok=0;actions_ok=0;details=[];review_changes=0
    for i,(row,saved) in enumerate(zip(cases,r['cases'],strict=True)):
        raw=check(1+2*i,'skill_extract',EXTRACT_ENTITY,dict(sources=row['sources']))
        review=check(2+2*i,'skill_review',REVIEW,dict(sources=row['sources'],proposed=raw))
        facts,evidence,rejected=reviewed_facts(raw,review,row['sources']);action=decide(skill,facts)['action']
        assert facts==saved['facts'] and evidence==saved['evidence'] and rejected==saved['rejected']
        assert action==saved['action'] and saved['passed']==(facts==row['expected'] and action==row['expected_action'])
        base,_,_=grounded_facts(raw,row['sources']);before_action=decide(skill,base)['action']
        facts_ok+=facts==row['expected'];actions_ok+=action==row['expected_action'];review_changes+=base!=facts
        details.append(dict(case=row['name'],facts_correct=facts==row['expected'],action_correct=action==row['expected_action'],
            before_review_action=before_action,after_review_action=action,expected_action=row['expected_action'],review_changed_facts=base!=facts,
            error_fields=[k for k in facts if facts[k]!=row['expected'][k]]))
    assert len(parts)==len(ids)==ledger['calls']==r['physical_calls']==33 and tokens==r['known_tokens']==ledger['used_tokens']
    assert not ledger['unknown_reserved_tokens'] and not r['accepted'] and not load(out/'LINEAGE.json')['deployed']
    audit=dict(passed=True,protocol_sha256=sha(out/'PROTOCOL.json'),acceptance_sha256=sha(out/'ACCEPTANCE.json'),
        requests_verified=len(parts),physical_calls=len(parts),known_tokens=tokens,unknown=0,roles=dict(roles),development_grid=648,
        new_cases=16,full_fact_vectors_correct=facts_ok,actions_correct=actions_ok,review_changed_cases=review_changes,
        admission_passed=False,deployed=False,cases=details,actual_cost_cny=None,
        conclusion='Executable coverage fixed but semantic admission failed. A second model agreed with the unsupported country-to-abroad inference; two other fact mismatches left the action correctly deferred. No native deployment or RSI gain.')
    save(out/'OFFLINE_AUDIT.json',audit);save(ROOT/'reports/TAU2_ENTITY_SKILL_ADMISSION_AUDIT_20261117.json',audit)
    print(json.dumps({k:v for k,v in audit.items() if k!='cases'}))


if __name__=='__main__':audit(Path(sys.argv[1]).resolve())
