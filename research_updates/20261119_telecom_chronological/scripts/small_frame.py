"""Check the official 20-task Telecom split for input overlap with the 114 development tasks."""
from collections import Counter
from hashlib import sha256
import json

from continue_study import load,save
from order_trial import OUT,PRIOR


def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def fingerprint(task):
    state=task['initial_state']
    stringify=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False)
    return digest(dict(data=state.get('initialization_data'),messages=state.get('message_history'),
                       actions=sorted(stringify(a) for a in state.get('initialization_actions') or [])))


def main():
    folder=PRIOR/'official_split'
    manifest=load(PRIOR/'PUBLIC_SPLIT.json')
    splits=load(folder/'split_tasks.json')
    raw=load(folder/'tasks.json')
    tasks=raw['tasks'] if isinstance(raw,dict) else raw
    by_id={t['id']:t for t in tasks}
    reference=set(splits['base'])
    small=splits['small']
    protected={fingerprint(by_id[i]) for i in reference}
    groups=Counter(fingerprint(by_id[i]) for i in small)
    rows=[dict(id_sha256=sha256(i.encode()).hexdigest(),initial_state_sha256=fingerprint(by_id[i]),
               in_base_by_id=i in reference,in_base_by_initial_state=fingerprint(by_id[i]) in protected) for i in small]
    assert len(reference)==114 and len(set(small))==len(rows)==20
    value=dict(official_commit=manifest['official_sha'],source_split_blob=manifest['split_blob'],source_task_blob=manifest['task_blob'],
               official_split='small',base_n=len(reference),small_n=len(rows),shared_ids=sum(r['in_base_by_id'] for r in rows),
               small_tasks_with_base_initial_state=sum(r['in_base_by_initial_state'] for r in rows),distinct_small_initial_states=len(groups),
               group_sizes=sorted(groups.values(),reverse=True),cases=rows,observed_rewards=0,model_calls=0,
               protocol_note='This is an input-overlap check against the base114 trial. Initial state hashes cover initialization data, starting messages and the unordered multiset of initialization actions. It does not establish zero exposure in the model training data or all other public experiments.')
    save(OUT/'SMALL_FRAME.json',value)
    print(json.dumps({k:v for k,v in value.items() if k not in ('cases','protocol_note','group_sizes')}),flush=True)


if __name__=='__main__':
    main()
