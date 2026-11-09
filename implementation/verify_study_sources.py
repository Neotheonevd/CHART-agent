"""Verify public provenance using GETs only; no local content is transmitted."""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--plan',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
plan=json.loads(args.plan.read_text(encoding='utf-8'))
proof=[]
for item in plan['cases']:
    if item['dataset']=='whowhen':
        url=item['public_url'].replace('https://github.com/','https://raw.githubusercontent.com/').replace('/blob/','/')
        url=url.replace('Who&When','Who%26When')
        with urllib.request.urlopen(url,timeout=30) as response:
            raw=response.read(2000000)
        sha=hashlib.sha256(raw).hexdigest()
        assert sha==item['sha256']==hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()
        proof.append({'dataset':'whowhen','case_id':item['case_id'],'public_url':url,'byte_identical_sha256':sha})
source=plan['pro_public_source']
url='https://huggingface.co/api/datasets/Leoxx/whowhen_pro/tree/'+source['revision']+'/data'
with urllib.request.urlopen(url,timeout=30) as response:
    listing=json.loads(response.read())
entry=next(row for row in listing if row['path']=='data/text.jsonl')
public_sha=entry['lfs'].get('oid') or entry['lfs'].get('sha256')
public_sha=public_sha.removeprefix('sha256:')
assert public_sha==source['sha256']
local_raw=Path('C:/Users/Lenovo/Desktop/CODA-ReID/research/corex/data/whowhen_pro/text.jsonl')
assert hashlib.sha256(local_raw.read_bytes()).hexdigest()==public_sha
for item in plan['cases']:
    if item['dataset']=='whowhen_pro':
        assert hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()==item['sha256']
        proof.append({'dataset':'whowhen_pro','case_id':item['case_id'],'public_source_metadata':url,
                      'raw_public_lfs_sha256':public_sha,'label_free_official_rendering_sha256':item['sha256']})
args.output.write_text(json.dumps({'network':'GET public sources/metadata only; no local bytes or credentials sent',
    'proofs':proof,'tau2':'Local official synthetic environment; public user facts/tools/diagnostics only. Hidden initial state and assertions are not inference fields.'},indent=2),encoding='utf-8')
print(json.dumps({'verified_public_cases':len(proof),'all_checks_passed':True}))
