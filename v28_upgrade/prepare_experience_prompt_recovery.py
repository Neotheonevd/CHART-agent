"""Materialize all184 experience indexes; zero provider/model calls."""
import argparse
from pathlib import Path

from run_attribution import HERE,save
from run_who184_accumulation import read,sha,study
from v28_rsi.experience_feedback import build_feedback,size
from v28_rsi.external_prompt_policy import ExternalPromptPolicy


def main(name):
    source=study('who184_accumulation_57')
    seal=read(source/'PREDICTIONS_FROZEN.json')
    assert len(seal)==368 and all(sha(source/p)==v for p,v in seal.items())
    rows=read(source/'COHORT.json');out=study(name)
    out.mkdir(exist_ok=False)
    coverage=[];parent=ExternalPromptPolicy()
    for start in range(0,len(rows),16):
        group=rows[start:start+16];merged={}
        for arm in ('fixed','recursive'):
            results=[{arm:read(source/'cases'/r['case']/arm/'PREDICTION.json')} for r in group]
            packet,store=build_feedback(group,results,arm)
            merged.update(store.export())
            folder=out/'blocks'/str(start)/arm
            save(folder/'EXPERIENCE_INDEX.json',packet)
            save(folder/'TASK_LEARNING_REQUEST_TEMPLATE.json',parent.learning_request(phase='task',feedback=packet))
            # Actual update attempts are needed before a live meta call; this is only a template.
            save(folder/'META_LEARNING_REQUEST_TEMPLATE.json',parent.learning_request(phase='meta',feedback=packet))
            coverage.append({'start':start,'arm':arm,'input':len(group),
                'indexed':len(packet['events']),'bytes':size(packet),'omitted':0})
        save(out/'blocks'/str(start)/'ORIGINAL_WITNESSES.json',merged)
    save(out/'READINESS.json',{'source':'who184_accumulation_57',
        'source_seal_sha256':sha(source/'PREDICTIONS_FROZEN.json'),
        'scope':'Historical feedback reconstruction only. No new predictions or scores; templates have not been sent.',
        'physical_api_calls':0,'model_tokens':0,'n':184,'coverage':coverage,
        'changes':['Every trajectory indexed; complete original witnesses addressable by hash.',
            'Task and meta schemas separated; later task requests can actually include selected successor prompt guidance.',
            'Append-only rules archived as data without compiling text into executor source.',
            'New hypotheses inactive by default; original comparison request is exact unless explicitly selected.'],
        'pending':['Wire and validate the budgeted original-witness retrieval/proposal loop.',
            'Implement independent rule-effect admission and rollback; provenance/format validity is insufficient.',
            'Evaluate real task behavior and recursive gain under prospectively frozen same-budget controls.',
            'Source/candidate acquisition upgrade still needed for missing-step errors.'],
        'score_gain_claim':False})
    code=[Path(__file__),HERE/'v28_rsi/experience_feedback.py',HERE/'v28_rsi/external_prompt_policy.py',
        HERE/'tests/test_experience_prompt_learning.py']
    save(out/'CODE_PINS.json',{str(p.relative_to(HERE)):sha(p) for p in code})
    save(out/'ARTIFACTS_FROZEN.json',{p.relative_to(out).as_posix():sha(p) for p in out.rglob('*.json')})
    print('EXPERIENCE_RECOVERY_READY',name,'184of184_per_arm','0API')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True)
    main(p.parse_args().run)
