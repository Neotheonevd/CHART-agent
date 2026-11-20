"""One syntax-only trailing-comma repair after all model outputs are sealed."""
from score_reference import label_rows
from common import *

out=ROOT/'runs/trail_official_raw_full148_merged_20261116_01';folder=out/'scoring_labels'
assert (out/'PREDICTIONS_FROZEN.json').exists()
assert (ROOT/'runs/trail_lossless_pilot12_20261116_01/PREDICTIONS_FROZEN.json').exists()
diagnostic=load(folder/'REMAINING_LABEL_SYNTAX_DIAGNOSTIC.json');case=diagnostic['case']
source=folder/(case+'.json');raw=source.read_bytes();assert sha(source)==diagnostic['sha256']
text=raw.decode('utf-8');pos=diagnostic['position'];assert text[pos]==']'
comma=pos-1
while text[comma].isspace():comma-=1
assert text[comma]==',' and text[comma+1:pos].isspace()
fixed=text[:comma]+text[comma+1:];parsed=json.loads(fixed)
target=folder/'syntax_normalized'/(case+'.json');target.parent.mkdir(exist_ok=False)
with target.open('xb') as stream:stream.write(fixed.encode('utf-8'))
rule=dict(case=case,original_sha256=sha(source),effective_sha256=sha(target),deleted_character=',',deleted_character_index=comma,
    deleted_byte_index=len(text[:comma].encode('utf-8')),effective_relative_path=str(target.relative_to(folder)),
    invariant='Exactly one comma before closing array removed; all other bytes identical. No error categories, locations, descriptions, impact or scores edited.',
    label_authority='Official original invalid JSON retained verbatim; syntax-normalized score is a separately declared variant, not original file bytes.',
    original_code_behavior='Original json.load cannot parse this gold file and main skips the trace. Report that original output separately.',
    frozen_predictions_sha256=sha(out/'PREDICTIONS_FROZEN.json'),frozen_pilot_sha256=sha(ROOT/'runs/trail_lossless_pilot12_20261116_01/PREDICTIONS_FROZEN.json'))
save(folder/'SYNTAX_NORMALIZATION.json',rule)
verified=[]
for row in label_rows(out):
    path=folder/(row['case']+'.json');assert blob(path.read_bytes())==row['git_blob_sha'] and path.stat().st_size==row['size']
    if row['case']!=case:load(path)
    verified.append(dict(**row,sha256=sha(path),original_json_valid=row['case']!=case))
save(folder/'ACQUISITION_COMPLETE.json',dict(verified=148,files=verified,failures=[],original_json_valid=147,
    syntax_only_normalized=1,original_acquisition_log_sha256=sha(folder/'ACQUISITION.json'),syntax_normalization_sha256=sha(folder/'SYNTAX_NORMALIZATION.json')))
print(canonical(dict(bytes_verified=148,original_json_valid=147,syntax_only_normalized=1,deleted_byte_index=rule['deleted_byte_index'],model_calls=0)))
