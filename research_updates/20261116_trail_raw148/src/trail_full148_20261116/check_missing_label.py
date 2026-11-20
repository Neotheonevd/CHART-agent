"""Acquire the remaining pinned label bytes before diagnosing its JSON syntax."""
import urllib.parse
import urllib.request
from score_reference import label_rows
from common import *

out=ROOT/'runs/trail_official_raw_full148_merged_20261116_01';folder=out/'scoring_labels'
acquisition=load(folder/'ACQUISITION.json');missing={r['case'] for r in acquisition['failures']}
rows=[r for r in label_rows(out) if r['case'] in missing];assert len(rows)==1
row=rows[0];url='https://raw.githubusercontent.com/patronus-ai/trail-benchmark/main/'+urllib.parse.quote(row['path'],safe='/')
with urllib.request.urlopen(url,timeout=60) as response:data=response.read(5000000)
assert len(data)==row['size'] and blob(data)==row['git_blob_sha']
target=folder/(row['case']+'.json')
with target.open('xb') as stream:stream.write(data)
diagnostic=dict(case=row['case'],path=row['path'],size=len(data),git_blob_sha=blob(data),sha256=sha(target),
    starts_utf8_bom=data.startswith(b'\xef\xbb\xbf'),model_calls=0)
try:json.loads(data);diagnostic['json_valid']=True
except json.JSONDecodeError as exc:
    diagnostic.update(json_valid=False,message=exc.msg,line=exc.lineno,column=exc.colno,position=exc.pos,
        syntax_context=data.decode('utf-8')[max(0,exc.pos-35):exc.pos+35])
save(folder/'REMAINING_LABEL_SYNTAX_DIAGNOSTIC.json',diagnostic);print(canonical(diagnostic))
