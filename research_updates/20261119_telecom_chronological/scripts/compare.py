"""Join chronological native replays to the underlying complete DeepSeek provider responses."""
from collections import Counter
from functools import lru_cache
from hashlib import sha1,sha256
from pathlib import Path
import sys

from audit import case_directory
from continue_study import FROZEN,FULL,HIST,OUT,PREFIX,SHARED,load,original,save,sha,verified_inputs
from lineage import build as trace_learning


PEER_REV='3166604ac0eaee0b6456e4a378c4aa02a7987c62'
PEER='v28_upgrade/experiments/ceri_frozen_20261116/'
PEER_BLOBS={'MAIN_RESULTS.json':'c6504d6059d8589cf4cb3250885e655e864437ed',
            'TELECOM_LINEAGE.json':'b1b3ec3af78609479375a7205e5ddacf792e5a61',
            'TELECOM_PAIRS.json':'d99d0f542cfa6832ec79a82fabf3633a833f4729',
            'RSI_CHECKPOINTS.json':'7b16355d9e83f31a9b1041ef8495888a8e3198af'}


def partner():
    base=HIST/'src/upstream_3166604'/PEER
    for name,value in PEER_BLOBS.items():
        # The Windows source archive expanded Git's LF line endings to CRLF.
        raw=(base/name).read_bytes().replace(b'\r\n',b'\n')
        assert sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==value,name
    main=load(base/'MAIN_RESULTS.json')['telecom_114']
    line=load(base/'TELECOM_LINEAGE.json')['ceri_graph_abc']
    paired=load(base/'TELECOM_PAIRS.json')
    observed=[n+1 for n in line['observed_tasks']]
    common=main['common_case_numbers']
    assert sorted(set(observed))==observed and len(observed)==paired['passed']==main['scored']['ceri_graph_abc']==95
    assert len(set(common))==main['common_count']==82 and set(common).issubset(observed)
    assert paired['attempted']==paired['scheduled']==main['scheduled']==114
    assert all(set(pair['gains']+pair['losses']).issubset(observed) for pair in paired['historical_pairs'].values())
    return dict(commit=PEER_REV,blobs=PEER_BLOBS,scheduled=paired['scheduled'],attempted=paired['attempted'],
                successes=paired['passed'],scored_by_arm=main['scored'],common_case_numbers=common,
                common_successes=main['same_case_success'],observed_feedback_case_numbers=observed,
                no_recorded_feedback_case_numbers=sorted(set(range(1,115))-set(observed)),
                case_number_semantics='One-based positions in the collaborator protocol. observed_tasks contains feedback indices. The 95 feedback positions match the scored count and contain all 82 common numbers; the committed summary does not include the ordered task IDs or all 114 raw reward rows.',
                historical_pairs=paired['historical_pairs'],updates=[dict(case=i['task']+1,layer=i['layer'],route=i['route'],state=i['state']) for i in line['lineage']],
                collaborator_ledger=paired['usage'],same_physical_responses_as_this_study=False)


@lru_cache(maxsize=256)
def ledger(network):
    return load(network/'api.json')['receipts']


provider=original.HTTPDiagnosisProvider(original.HTTPConfig(response_mode='native_message',max_output_tokens=2048))


@lru_cache(maxsize=None)
def verify_wire(part):
    network=part.parent.parent
    ordinal=int(part.name.split('_')[1])
    rec=ledger(network)[ordinal-1]
    assert rec['call_index']==ordinal and rec['http_status']==200 and rec['status']=='COMPLETE'
    assert rec['automatic_retry'] is False and rec['dry_run'] is False
    req=load(part/'REQUEST.json')
    body,reservation=provider.prepare(req)
    assert original.digest(body)==rec['request_hash'] and reservation==rec['reserved_tokens']
    raw=network/rec['wire_response_file']
    assert sha(raw)==rec['response_sha256']
    envelope=load(raw)
    native=load(part/'NATIVE_MESSAGE.json')
    message=envelope['choices'][0]['message']
    assert message==load(part/'RESULT.json')==native['raw_data']['message']
    assert original.digest(message)==rec['parsed_response_hash']
    assert envelope['id']==rec['response_id']==native['raw_data']['response_id']
    assert envelope['model']==rec['response_model']==native['raw_data']['model']=='deepseek-flash'
    assert rec['audit_role']==req['audit_role'] and rec['usage']==envelope['usage']==native['usage']
    usage=rec['usage']
    assert usage['total_tokens']==usage['prompt_tokens']+usage['completion_tokens']
    identifier=sha256(envelope['id'].encode('utf-8')).hexdigest()
    return dict(response_id_sha256=identifier,request_sha256=rec['request_hash'],wire_sha256=rec['response_sha256'],
                role=rec['audit_role'],response_model=envelope['model'],http_status=rec['http_status'],
                tokens=usage['total_tokens'],prompt_tokens=usage['prompt_tokens'],completion_tokens=usage['completion_tokens'],
                cache_hit_tokens=usage.get('prompt_cache_hit_tokens'),cache_miss_tokens=usage.get('prompt_cache_miss_tokens'),
                request_file_sha256=sha(part/'REQUEST.json'),native_message_sha256=sha(part/'NATIVE_MESSAGE.json'))


def source_sequence(row,arm):
    folder=case_directory(row,arm)
    sequence=load(folder/'RESPONSE_SEQUENCE.json')
    added=row['index']>=97 and arm==FROZEN
    rooted=SHARED if added else HIST
    collected=[]
    for ordinal,item in enumerate(sequence,1):
        part=(rooted/item['origin']).resolve()
        assert part.is_relative_to(HIST/'runs') or part.is_relative_to(OUT)
        receipt=verify_wire(part)
        assert receipt['tokens']==item['tokens'] and receipt['role']==item['role']
        assert receipt['request_file_sha256']==item['request_sha256'] and receipt['native_message_sha256']==item['native_message_sha256']
        fresh=part.is_relative_to(OUT)
        assert fresh==(added and not item['cached'])
        collected.append((item['cached'],fresh,receipt,ordinal))
    flags=[cache for cache,*_ in collected]
    assert flags==sorted(flags,reverse=True)
    return collected


def signed_cases(pairs,key):
    deltas=[r[FULL][key]-r[FROZEN][key] for r in pairs]
    return dict(fewer=sum(i<0 for i in deltas),equal=deltas.count(0),more=sum(i>0 for i in deltas),net=sum(deltas))


def summarize(pairs,receipts,history):
    groups={}
    for arm in (FULL,FROZEN):
        data=[r[arm] for r in pairs]
        decisions=Counter()
        planner=Counter()
        for r in data:
            decisions.update(r['decisions'])
            planner.update(r['planner_decisions'])
        groups[arm]=dict(scored=len(data),successes=sum(r['reward']==1 for r in data),
                         logical_calls=sum(r['calls'] for r in data),logical_tokens=sum(r['tokens'] for r in data),
                         native_steps=sum(r['steps'] for r in data),policy_change_cases=[i+1 for i,r in enumerate(data) if r['policy_changed']],
                         observed_feedback_tasks=sum(r['observed'] for r in data),planner_triggered_cases=sum(bool(r['planner_decisions']) for r in data),
                         decisions=dict(decisions),planner_decisions=dict(planner),roles={role:sum(r['roles'].get(role,0) for r in data) for role in ('agent','user','judge')})
    paired=dict(wins=[r['index']+1 for r in pairs if r[FULL]['reward']>r[FROZEN]['reward']],
                losses=[r['index']+1 for r in pairs if r[FULL]['reward']<r[FROZEN]['reward']],
                ties=sum(r[FULL]['reward']==r[FROZEN]['reward'] for r in pairs),
                identical_whole_native_reference=sum(r[FROZEN]['prefix_end'] is None for r in pairs),
                first_divergence_cases=[r['index']+1 for r in pairs if r[FROZEN]['prefix_end'] is not None],
                calls_full_minus_frozen=signed_cases(pairs,'calls'), tokens_full_minus_frozen=signed_cases(pairs,'tokens'),
                steps_full_minus_frozen=signed_cases(pairs,'steps'),different_tool_action_sequences=sum(r[FULL]['action_sequence_sha256']!=r[FROZEN]['action_sequence_sha256'] for r in pairs))
    usage={k:sum(r[k] for r in receipts) for k in ('tokens','prompt_tokens','completion_tokens')}
    prep=load(PREFIX/'SUMMARY.json')
    assert prep['unknown_reserved_tokens']==0
    return dict(cohort=len(pairs),arms=groups,paired=paired,
                continuation=dict(new_calls=len(receipts),**usage,from_tasks=sum(r['index']>=97 and r[FROZEN]['physical_calls_at_branch_creation']>0 for r in pairs),
                                  distinct_ids=len({x['response_id_sha256'] for x in receipts}),unknown_requests=0,actual_cost_cny=None),
                chronological_prefix_physical=dict(new_calls=prep['new_calls'],tokens=prep['new_tokens']),
                unique_historical_wires=history['distinct_used_responses'],shared_response_prefix=True,
                independent_sampling=False,previously_exposed_public_tasks=True, collaborator_direct_paired_test=False)


def compare():
    protocol,_,rows,_=verified_inputs()
    receipts,pairs,source_checks=[],[],[]
    historical={}
    native={}
    for name,want in (('HISTORICAL_NATIVE.json',211),('CONTINUED_NATIVE.json',17)):
        values=load(OUT/name)
        assert values['passed'] and len(values['replays'])==want and values['source_sha256']==sha(Path(__file__).with_name('audit.py'))
        assert values['protocol_sha256']==sha(OUT/'PROTOCOL.json')
        for r in values['replays']:
            key=(r['index'],r['arm'])
            assert key not in native
            native[key]=r
    official=HIST/'src/tau2_v012_40f46d35/data/tau2/domains/telecom/tasks.json'
    ids=[x['id'] for x in load(official)]
    assert ids==[load(original.BASE/r['case']/'INFERENCE_TASK.json')['id'] for r in rows]
    for row in rows:
        index=row['index']
        pair=dict(index=index,case=row['case'],official_task_id_sha256=sha256(ids[index].encode()).hexdigest())
        hashes={}
        for arm in (FULL,FROZEN):
            r=native[index,arm]
            assert row['case']==r['case'] and (not index or r['before_hash']==pairs[-1][arm]['after_hash'])
            seq=source_sequence(row,arm)
            assert len(seq)==r['calls'] and sum(item['tokens'] for _,_,item,_ in seq)==r['tokens']
            assert sum(cached for cached,*_ in seq)==r['cached_calls']
            assert len({item['response_id_sha256'] for _,_,item,_ in seq})==len(seq)
            hashes[arm]=[item['response_id_sha256'] for _,_,item,_ in seq]
            for _,fresh,receipt,ordinal in seq:
                if fresh:
                    receipts.append(dict(index=index,case=row['case'],logical_ordinal=ordinal,**receipt))
                else:
                    rid=receipt['response_id_sha256']
                    assert rid not in historical or historical[rid]==receipt
                    historical[rid]=receipt
            source_checks.append(dict(index=index,arm=arm,logical_calls=len(seq),historical=sum(not fresh for _,fresh,_,_ in seq),
                                      sequence_of_provider_ids_sha256=original.digest(hashes[arm])))
            pair[arm]={k:v for k,v in r.items() if k not in ('arm','case','index')}
        shared=pair[FROZEN]['cached_calls']
        assert hashes[FROZEN][:shared]==hashes[FULL][:shared]
        assert not set(hashes[FROZEN][shared:]).intersection(hashes[FULL])
        pairs.append(pair)
    assert len(native)==2*len(pairs)==228
    assert len({r['response_id_sha256'] for r in receipts})==len(receipts)
    assert not historical.keys() & {r['response_id_sha256'] for r in receipts}
    # The first97 newly generated legacy receipts and older coupled source responses belong to history here.
    history=dict(distinct_used_responses=len(historical),tokens_on_distinct_responses=sum(r['tokens'] for r in historical.values()),
                 requested_model=protocol['native']['model'], actual_response_models=dict(Counter(x['response_model'] for x in historical.values())),
                 all_200_and_complete=True, per_sequence=source_checks)
    for arm in (FULL,FROZEN):
        assert pairs[0][arm]['before_hash']==pairs[0][FULL]['before_hash']
    scores=summarize(pairs,receipts,history)
    assert scores['continuation']['new_calls']==sum(r['new_calls'] for r in load(OUT/'CONTINUATION.json'))
    assert scores['continuation']['tokens']==sum(r['new_tokens'] for r in load(OUT/'CONTINUATION.json'))
    peer=partner()
    for name,value in (('SCORES.json',scores),('PAIRS.json',pairs),('RECEIPTS_HASHED.json',receipts),('PEER_BASELINE.json',peer),('HISTORICAL_WIRE_AUDIT.json',history),('LINEAGE.json',trace_learning(rows,pairs))):
        save(OUT/name,value)
    assert load(OUT/'PUBLIC_SPLIT.json')['frozen_tasks_sha256']==sha(official)
    filenames=('PROTOCOL.json','PROTOCOL_FROZEN.json','PREFLIGHT.json','SCORES.json','PAIRS.json','RECEIPTS_HASHED.json','PEER_BASELINE.json','HISTORICAL_WIRE_AUDIT.json','LINEAGE.json','PUBLIC_SPLIT.json')
    save(OUT/'EVIDENCE.json',dict(cohort=114,native_replays=228,official_source='40f46d3540dc95aca145ddecb0464fdd9a1e8c15',
         official_telecom_tasks_sha256=sha(official),train_test_scope='Existing public development runs, native ALL evaluation',
         checked_transitions=sum(p[arm]['steps'] for p in pairs for arm in (FULL,FROZEN)),
         checked_receipt_occurrences=sum(p[arm]['calls'] for p in pairs for arm in (FULL,FROZEN)),
         sha256={name:sha(OUT/name) for name in filenames}))
    for arm in (FULL,FROZEN):
        g=scores['arms'][arm]
        print(arm,g['successes'],g['logical_calls'],g['logical_tokens'],g['policy_change_cases'])
    print(scores['paired'],scores['continuation'],flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['peer']:
        save(OUT/'PEER_BASELINE.json',partner())
    else:
        compare()
