"""One same-task strong-executor regression, not an RSI result."""
import argparse
import json
import os
from pathlib import Path
import traceback

from run_attribution import HERE, load_config, save
from run_capability_pilot import study, read, sha
from run_repair_archive_trial import env, restore_caches
import run_three_capability_trial as base
from v28_rsi.repair_prompt_trial import public
from v28_rsi.program_agent import ProgramAgent
from v28_rsi.strong_ledger_policy import StrongLedgerPolicy
from v28_rsi.strong_ledger_agent import StrongLedgerEpisode
from v28_rsi.ledger_prompt_overlay import ledger_template_manifest


def prepare(name):
    out = study(name)
    out.mkdir(exist_ok=False)
    source = study('repair_archive_69')
    row = read(source / 'COHORT.json')['repair'][0]
    assert row['stream_split'] == 'train'
    save(out / 'ROW.json', row)
    save(out / 'CONTEXT.json', read(source / 'native_contexts/0.json'))
    policy = StrongLedgerPolicy.seed()
    save(out / 'POLICY.json', policy.export())
    pins = {}
    files = [Path(__file__), HERE / 'run_repair_archive_trial.py', HERE / 'run_three_capability_trial.py',
        HERE / 'run_attribution.py', HERE / 'run_repair.py', HERE / 'run_capability_pilot.py',
        HERE / 'run_who184_guarded.py', HERE / 'run_who184_accumulation.py',
        *list((HERE / 'v28_rsi').rglob('*.py')), HERE.parent / 'upgrade_v2/runtime/http_provider.py',
        HERE.parent / 'implementation/corex_rsi/tau2_adapter.py']
    for path in files:
        rel = path.relative_to(HERE.parent).as_posix()
        target = out / 'code_snapshot' / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        pins[rel] = sha(path)
    save(out / 'PROTOCOL.json', {'scope': 'One previously observed development failure; regress old strong task solver on same snapshot. No evolution and no new generalization claim.',
        'limits': {'model_calls':32,'tokens':700000,'replays':24,'queries':12},
        'template':ledger_template_manifest(),'code':pins,
        'no_retry':True,'no_gold_or_handwritten_solution':True,
        'comparison':'Same first training task as68/69, same hard ceilings. Any gain belongs to the pre-existing strong solver, not RSI.'})
    save(out / 'INPUTS_FROZEN.json', {p.name:sha(p) for p in out.glob('*.json')})
    print('STRONG_REFERENCE_FROZEN', name, flush=True)


def execute(name):
    out = study(name)
    for rel,pin in read(out/'INPUTS_FROZEN.json').items():assert sha(out/rel)==pin
    for rel,pin in read(out/'PROTOCOL.json')['code'].items():assert sha(HERE.parent/rel)==pin
    with (out/'STARTED.json').open('x',encoding='utf-8') as f:json.dump({'pid':os.getpid(),'no_restart':True},f)
    load_config()
    from v28_rsi.pooled_http import install
    install()
    base.transport.transport.MAX_CALLS=32
    base.transport.transport.MAX_TOKENS=700000
    gate=base.transport.GuardedGate(out)
    row=read(out/'ROW.json')
    diagnosis=public(read(out/'CONTEXT.json')['task_input'].get('v28_diagnosis'),(row['task_id'],row['case_id']))
    model=base.Model(gate,out/'model',calls=32,token_cap=700000)
    engine=ProgramAgent(model,phase='repair',env=env(row),diagnosis=diagnosis,
        max_calls=32,max_replays=24,max_queries=12,host_paired_revisions=True,evidence_feedback=True)
    episode=StrongLedgerEpisode(engine,StrongLedgerPolicy.seed(),task_key=row['case_id'],
        split='train',namespace='strong_reference',within=False,recursive=False)
    errors=[]
    for turn in range(12):
        if engine.calls>=32 or engine.replays>=24 or model.blocked_unknown:break
        before=engine.calls
        try:episode.run_round()
        except Exception as exc:
            errors.append({'type':type(exc).__name__,'traceback':traceback.format_exc()})
            if model.blocked_unknown:break
        save(out/'PROGRESS.json',episode.report())
        print('STRONG_ROUND',turn,engine.calls,engine.replays,engine.incumbent['outcome'].get('success'),flush=True)
        if engine.incumbent['outcome'].get('success') or engine.calls==before:break
    result=episode.report()
    result.update(success=bool(engine.incumbent['outcome'].get('success')),best=engine.incumbent,
        total_logical_calls=engine.calls,total_logical_tokens=engine.logical_tokens,errors=errors,
        rsi_gain=False,interpretation='Old strong task solver regression only; no learned method or recursive improvement.')
    save(out/'RESULT.json',result)
    save(out/'PREDICTIONS_FROZEN.json',{'sha256':sha(out/'RESULT.json')})
    print('STRONG_REFERENCE_COMPLETE',result['success'],engine.calls,engine.replays,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--stage',choices=['prepare','execute'],required=True)
    args=p.parse_args();(prepare if args.stage=='prepare' else execute)(args.run)
