"""Verify the upstream Who&When task ID directly against pinned Git blobs and the frozen public inputs."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'who_task_family_20261118'))
import family_trial as family

a,s=family.a,family.s
load,save,sha=s.load,s.save,s.sha
ROOT=s.ROOT
DATA=ROOT.parent/'datasets/Agents_Failure_Attribution'
COMMIT='1bcbbd96ba563400cededae6189833b8ea59dcae'
OUT=ROOT/'runs/who_native_family_registry184_20261118_01'


def git(*args,input=None):
    root=DATA.resolve().as_posix()
    return subprocess.run(['git','-c','safe.directory='+root,'-C',str(DATA),*args],
                          input=input,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True).stdout


def build(rows):
    assert git('rev-parse','HEAD').decode().strip()==COMMIT
    assert git('remote','get-url','origin').decode().strip().removesuffix('.git')=='https://github.com/ag2ai/Agents_Failure_Attribution'
    origins={r['case']:r for r in load(a.b.B.FACTS/'COHORT.json')}
    relative=['Who&When/'+r['group']+'/'+r['filename'] for r in rows]
    listing={}
    for line in git('ls-tree','-r','-z',COMMIT,'--','Who&When').split(b'\0'):
        if line:
            head,name=line.split(b'\t',1)
            listing[name.decode()]=head.split()[2].decode()
    object_ids=[listing[n] for n in relative]
    buffer=git('cat-file','--batch',input=('\n'.join(object_ids)+'\n').encode())
    pos=0;records=[]
    for r,name,oid in zip(rows,relative,object_ids,strict=True):
        end=buffer.index(b'\n',pos);header=buffer[pos:end].decode().split()
        assert header[:2]==[oid,'blob']
        start=end+1;end=start+int(header[2]);original=json.loads(buffer[start:end]);pos=end+1
        assert buffer[end:pos]==b'\n'
        src=origins[r['case']]
        assert sha(Path(src['source']))==src['source_sha256'] and Path(src['source']).resolve()==(DATA/name).resolve()
        working=load(Path(src['source']))
        clean=s.public_case(r)
        qid=original['question_ID']
        assert isinstance(qid,str) and qid and working['question_ID']==qid
        assert clean['question']==working['question']==original['question']
        assert clean['reference_task_answer']==working['ground_truth']==original['ground_truth']
        assert working['history']==original['history']
        records.append(dict(case=r['case'],group=r['group'],phase=r['phase'],family=family.runner.policy.digest('Who&When question_ID '+qid),
            wording=family.runner.policy.family(clean),public_sha256=r['public_sha256'],source_blob=oid,original_file_sha256=src['source_sha256']))
    assert pos==len(buffer)
    return records


def characterize(records):
    old=defaultdict(list);native=defaultdict(list)
    for r in records:
        old[r['wording']].append(r);native[r['family']].append(r)
    assert all(len({m['family'] for m in values})==1 for values in old.values())
    differing=[[dict(case=m['case'],phase=m['phase'],wording=m['wording']) for m in group]
               for group in native.values() if len({m['wording'] for m in group})>1]
    def stat(groups):
        cal={k for k,items in groups.items() if any(m['phase']=='calibration' for m in items)}
        ev={k for k,items in groups.items() if any(m['phase']=='evaluation' for m in items)}
        return dict(total=len(groups),multiplicities={str(k):v for k,v in Counter(map(len,groups.values())).items()},overlap=len(cal&ev),
            warm_questions=len(cal),evaluation_questions=len(ev),evaluation_only_questions=len(ev-cal),
            clean_training_cases=sum(m['phase']=='calibration' for k,items in groups.items() if k not in ev for m in items),
            evaluation_without_warm=sum(m['phase']=='evaluation' for k,items in groups.items() if k not in cal for m in items))
    return dict(upstream_commit=COMMIT,upstream_blobs=len(records),raw_task_ids=stat(native),verbatim_question_reference=stat(old),additional_families=differing)


def prepare():
    rows=family.verify();records=build(rows)
    OUT.mkdir(exist_ok=False)
    save(OUT/'FAMILIES.json',records)
    summary=characterize(records)
    save(OUT/'VERIFIED.json',dict(passed=True,metadata=summary,family_sha256=sha(OUT/'FAMILIES.json'),script_sha256=sha(Path(__file__))))
    print(summary['raw_task_ids'],flush=True)


def verify():
    rows=family.verify();proof=load(OUT/'VERIFIED.json')
    assert proof['passed'] and proof['family_sha256']==sha(OUT/'FAMILIES.json') and proof['script_sha256']==sha(Path(__file__))
    records=load(OUT/'FAMILIES.json')
    assert records==build(rows) and characterize(records)==proof['metadata']
    return rows,records


if __name__=='__main__':
    prepare()
