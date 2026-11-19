"""Compare IDs to the later official Telecom base split, independently of anyone's scores."""
import base64
from hashlib import sha1,sha256
import json
from pathlib import Path
import subprocess

from continue_study import HIST,OUT,load,save,sha


REV='937fe68bbcc41b81dd1471dea385224ae0662148'
FILE='data/tau2/domains/telecom/split_tasks.json'


def api(suffix):
    proc=subprocess.run(['gh','api','repos/sierra-research/tau2-bench/'+suffix],capture_output=True,timeout=60,check=True)
    return json.loads(proc.stdout)


def fetch(file):
    dest=OUT/'official_split'/Path(file).name
    item=api('contents/'+file+'?ref='+REV)
    data=dest.read_bytes() if dest.exists() else base64.b64decode(api('git/blobs/'+item['sha'])['content'])
    assert sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==item['sha']
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(data)
    return data,item['sha']


def main():
    split_raw,split_blob=fetch(FILE)
    split=json.loads(split_raw)
    tasks,task_blob=fetch('data/tau2/domains/telecom/tasks.json')
    loader,loader_blob=fetch('src/tau2/domains/telecom/environment.py')
    assert 'return [task for task in tasks if task.id in task_splits[task_split_name]]' in loader.decode()
    later=json.loads(tasks)
    if isinstance(later,dict):
        later=later['tasks']
    basenames=set(split['base'])
    official_base=[r['id'] for r in later if r['id'] in basenames]
    by_id={r['id']:r for r in later}
    assert len(by_id)==len(later) and len(official_base)==len(basenames)
    frozen=HIST/'src/tau2_v012_40f46d35/data/tau2/domains/telecom/tasks.json'
    frozen_tasks=load(frozen)
    ours=[r['id'] for r in frozen_tasks]
    assert len(ours)==len(set(ours))==114 and len(split['base'])==len(set(split['base']))
    matching=[(r,by_id[r['id']]) for r in frozen_tasks if r['id'] in by_id]
    fields=sorted(set.intersection(*(set(a)&set(b) for a,b in matching)))
    result=dict(official_sha=REV,split_blob=split_blob,task_blob=task_blob,loader_blob=loader_blob,frozen_tasks_sha256=sha(frozen),
                url='https://github.com/sierra-research/tau2-bench/blob/'+REV+'/'+FILE,native_n=len(ours),
                native_order_sha256=sha256(json.dumps(ours,ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),
                split_lengths={k:len(v) for k,v in split.items() if isinstance(v,list)},
                native_overlap={k:len(set(v)&set(ours)) for k,v in split.items() if isinstance(v,list)},
                same_order_as_base_list=ours==split['base'],native_positions_with_same_id_as_base=sum(a==b for a,b in zip(ours,split['base'])),
                same_as_official_loader_order=ours==official_base,native_positions_with_same_id_as_loader=sum(a==b for a,b in zip(ours,official_base)),
                identical_raw_tasks=sum(a==b for a,b in matching),matched_fields_equal={k:sum(a[k]==b[k] for a,b in matching) for k in fields},
                interpretation='This checks a named official split snapshot. The collaborator ordered task-ID list, environment seed and request series are not inferred from it.')
    save(OUT/'PUBLIC_SPLIT.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
