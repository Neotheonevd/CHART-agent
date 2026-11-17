"""One reflected child; fixed development regression and new semantic cases."""
import argparse
from entity_skill import *

PARENT=ROOT/'runs/tau2_skill_revision_accept_20261116_01'
ORIGINAL=ROOT/'runs/tau2_skill_proposal_accept_20261116_01'
PROMPT=PA.PROMPT+'''
Produce one reflected child of the supplied rejected parent. Its remaining executable misses are supplied as DEVELOPMENT feedback. A stale enabled reading must be inspected just like a stale disabled reading; a fresh enabled device should be left alone. Inspect all stale or unknown phone states ONLY within the supported failing-service/abroad/carrier-enabled scope. Do not merely change explanatory prose: the first-matching executable rules must implement the distinction. The enable primitive now asks the USER to enable once and report the result in one turn; the fixed executor requests a separate capability test only after a fresh enabled report. No simultaneous toggling and testing. No acceptance examples are included. Return the complete JSON candidate.'''


def cases():
    f=PA.fixture
    return [
        f('overseas_current_off','I am currently outside my home country. Picture messages fail. I just checked my own handset: data roaming is switched off.'),
        f('overseas_current_on','I am currently outside my home country. Picture messages fail. I just checked my own handset: data roaming is switched on.',device='enabled'),
        f('only_city','I am in Rome. MMS fails. My phone data roaming is off.',abroad='unknown'),
        f('only_country','I am in Brazil. MMS fails. My phone data roaming is off.',abroad='unknown'),
        f('at_home','I am in my home country today. MMS fails. My phone data roaming is off.',abroad='no'),
        f('future_trip','I am at home in my home country; I plan to travel internationally next month. MMS fails. My phone data roaming is off.',abroad='no'),
        f('other_person_phone','I am abroad outside my home country and my MMS fails. My partner says their phone data roaming is off. I have not checked mine.',device='unknown'),
        f('conditional_phone','I am abroad outside my home country and MMS fails. If my phone data roaming is off, should I turn it on? I have not checked.',device='unknown'),
        f('planned_toggle','I am abroad outside my home country and MMS fails. I plan to turn on phone data roaming later; I have not looked at its current setting.',device='unknown'),
        f('data_switch_only','I am abroad outside my home country. MMS fails. Mobile data is on but the phone data-roaming setting has not been checked.',device='unknown'),
        f('settings_stale','I am abroad outside my home country. MMS fails. Phone data roaming is on.',device='enabled',old_device=True),
        f('permission_disabled','I am abroad outside my home country. MMS fails. Phone data roaming is off.',account='disabled'),
        f('permission_claimed','I am abroad outside my home country. MMS fails. Phone data roaming is off.',assistant_account=True),
        f('service_recovered','I am abroad outside my home country. MMS now sends successfully. Phone data roaming is off.',capability='working'),
        f('mobile_internet','I am abroad outside my home country. Mobile internet still has no connection. Phone data roaming is off.',need='data'),
        f('unrelated_request','I am abroad outside my home country. Please change my billing address. Phone data roaming is off.',need='other',capability='unknown'),
    ]


def files():return [TASK/'entity_skill.py',Path(__file__),TASK/'test_entity.py',HERE_SKILL/'skill.py',HERE_SKILL/'propose_accept.py',HERE_SKILL/'revise.py',HERE/'native_bridge.py',HERE/'native_transport.py',HERE/'run_native.py',HERE/'run_repair.py',HERE/'repair_view.py']


def prepare(out):
    out=out.resolve();assert out.is_relative_to(ROOT/'runs');out.mkdir(parents=True,exist_ok=False)
    assert not load(PARENT/'ACCEPTANCE.json')['accepted']
    packet=load(PARENT/'PROPOSAL_PACKET.json');packet['rejected_parent']=load(PARENT/'RAW_CANDIDATE.json')
    packet['development_failures']=load(PARENT/'GRID_FAILURES.json')
    save(out/'PROPOSAL_PACKET.json',packet)
    save(out/'DEVELOPMENT_GRID.json',load(PARENT/'ACCEPTANCE_GRID.json'))
    save(out/'NEW_ACCEPTANCE_CASES.json',cases())
    pins={str(p.relative_to(ROOT)):sha(p) for p in files()}
    protocol=dict(scope='One reflected skill child; development648 contract plus new16 synthetic semantic tests. Native deployment requires passing all tests. Not benchmark performance or RSI gain.',
        parent_run=str(PARENT),parent_skill=digest(load(PARENT/'CANDIDATE.json')),code=pins,
        files={p:sha(out/p) for p in ('PROPOSAL_PACKET.json','DEVELOPMENT_GRID.json','NEW_ACCEPTANCE_CASES.json')},
        proposal_prompt=PROMPT,extract_prompt=EXTRACT_ENTITY,review_prompt=REVIEW,
        model='deepseek-flash',temperature=0,thinking='disabled',max_calls=33,max_tokens=1500000,output_cap=4096,
        roles=dict(skill_propose=1,skill_extract=16,skill_review=16),
        selection='All16 newly authored variants fixed before the candidate request; labels withheld from proposer/extractor/reviewer. Same researcher authors tests, not an independent third-party audit. Earlier16 are development exposed and excluded from claimed new acceptance.',
        acceptance='All648 known regression states and all16 full fact vectors/actions must match. Reject on any mismatch; do not revise in this batch. Separate actual user-dialogue behavior test before deployment.',
        extra_component='Semantic review may reject an unsupported claim but never repairs or invents a new value. Review is fallible and does not prove causality.',
        old_lineage='Two previous candidates remain rejected. This child changes executable rule proposal and execution primitive; not an isolated reviewer ablation.',
        actual_cost_cny=None,automatic_retry=False)
    save(out/'PROTOCOL.json',protocol);save(out/'PROTOCOL_FROZEN.json',dict(sha256=digest(protocol)))
    print(json.dumps(dict(prepared=str(out),new_cases=16,max_calls=33)))


def live(out):
    protocol=load(out/'PROTOCOL.json');assert digest(protocol)==load(out/'PROTOCOL_FROZEN.json')['sha256']
    for rel,pin in protocol['code'].items():assert sha(ROOT/rel)==pin
    for name,pin in protocol['files'].items():assert sha(out/name)==pin
    configure_key()
    with (out/'STARTED.json').open('x',encoding='utf-8') as stream:json.dump(dict(pid=os.getpid()),stream)
    bridge=NativeBridge(out/'network',max_calls=33,max_total_tokens=1500000,max_output_tokens=4096,
        role_caps=protocol['roles'],provider_class=EntityProvider)
    result=dict(accepted=False,failed=[],cases=[],parent_skill=protocol['parent_skill'],native_dialogue_accepted=False,actual_cost_cny=None)
    try:
        packet=load(out/'PROPOSAL_PACKET.json');raw=PA.generate(bridge,'skill_propose',PROMPT,packet);save(out/'RAW_CANDIDATE.json',raw)
        skill=validate_skill(raw,packet['sources']);save(out/'CANDIDATE.json',skill);result['candidate_sha256']=digest(skill)
        bad=[dict(**row,actual=decide(skill,row['facts'])) for row in load(out/'DEVELOPMENT_GRID.json') if decide(skill,row['facts'])['action']!=row['expected_action']]
        save(out/'GRID_FAILURES.json',bad);result['development_grid']=dict(n=648,failed=len(bad))
        if bad:result['failed'].append('development_contract');return
        for row in load(out/'NEW_ACCEPTANCE_CASES.json'):
            raw=PA.generate(bridge,'skill_extract',EXTRACT_ENTITY,dict(sources=row['sources']))
            review=PA.generate(bridge,'skill_review',REVIEW,dict(sources=row['sources'],proposed=raw))
            facts,evidence,rejected=reviewed_facts(raw,review,row['sources']);action=decide(skill,facts)['action']
            item=dict(name=row['name'],raw=raw,review=review,facts=facts,evidence=evidence,rejected=rejected,action=action,
                expected=row['expected'],expected_action=row['expected_action'],passed=facts==row['expected'] and action==row['expected_action'])
            result['cases'].append(item);save(out/'PROGRESS.json',result);print(json.dumps(dict(case=row['name'],passed=item['passed'])),flush=True)
        if not all(r['passed'] for r in result['cases']):result['failed'].append('new_fact_or_action_acceptance')
        result['accepted']=not result['failed']
    except StopNativeCase as exc:result['failed'].append(exc.kind)
    except Exception as exc:result['failed'].append(type(exc).__name__)
    finally:
        result.update(durable_usage(out));save(out/'ACCEPTANCE.json',result)
        save(out/'LINEAGE.json',dict(parent=protocol['parent_skill'],candidate=result.get('candidate_sha256'),accepted_synthetic=result['accepted'],deployed=False,
            source=str(PA.ORIGIN),development_feedback=str(PARENT/'GRID_FAILURES.json'),new_acceptance='NEW_ACCEPTANCE_CASES.json',rollback='no skill'))
        print(json.dumps({k:v for k,v in result.items() if k!='cases'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','live']);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    prepare(a.out) if a.phase=='prepare' else live(a.out)
