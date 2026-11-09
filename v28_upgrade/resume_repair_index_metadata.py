"""Audited pre-dispatch recovery for a growing host-side witness INDEX.

The frozen source, action receipts, prompts, budgets and task executor are not
edited. Only reading host-generated reference metadata gets a1MB ceiling.
Actual retrieved source evidence remains capped at65KB by the original stage.
"""
import argparse
import json
from pathlib import Path

import run_repair_prompt_trial as run
from run_attribution import save
from v28_rsi.experience_feedback import WitnessStore


def metadata_read(original,store,refs,*,max_bytes=65000):
    metadata=bool(refs) and all(ref in store._objects and
        set(json.loads(store._objects[ref])) in ({'complete_source_index'},{'complete_candidate_index'})
        for ref in refs)
    return original(store,refs,max_bytes=max(max_bytes,1000000) if metadata else max_bytes)


def main(name):
    out=run.study(name)
    assert (out/'learn1_STARTED.json').exists()
    assert not list((out/'round1').rglob('api.json')), 'Never replay a dispatched stage'
    assert not (out/'round1/POLICIES.json').exists()
    error=(out/'learn1.log').read_text(encoding='utf-8')
    assert 'Complete witnesses exceed this read budget' in error
    source=Path(__file__)
    manifest={'extension_sha256':run.sha(source),'prior_failure_log_sha256':run.sha(out/'learn1.log'),
        'prior_round0_seal_sha256':run.sha(out/'round0/CANDIDATES_FROZEN.json'),
        'previous_round1_model_dispatches':0,'host_index_read_max_bytes':1000000,
        'model_source_witness_read_max_bytes':65000,'source_actions_shortened':False,
        'scope':'Pre-dispatch host metadata capacity repair only; no prior task rerun, no budget reset.'}
    save(out/'INDEX_METADATA_RECOVERY.json',manifest)
    (out/'runtime_extension').mkdir(exist_ok=True)
    (out/'runtime_extension'/source.name).write_bytes(source.read_bytes())
    old_read=WitnessStore.read;old_verify=run.verify
    WitnessStore.read=lambda self,refs,*,max_bytes=65000:metadata_read(old_read,self,refs,max_bytes=max_bytes)
    run.verify=lambda name,stage:old_verify(name,stage+'_metadata_recovery')
    try:run.learn(name,1)
    finally:
        WitnessStore.read=old_read;run.verify=old_verify
    save(out/'round1/COMPATIBILITY_MANIFEST.json',manifest)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True)
    main(parser.parse_args().run)
