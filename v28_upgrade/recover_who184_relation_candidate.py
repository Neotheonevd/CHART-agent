"""Test the sealed relation edit that was blocked by a no-op Reader subedit."""
import json
from pathlib import Path

import run_who184_relation_rsi as trial
from draft_rsi.lineage import DraftLedger
from draft_rsi.relation_revision import edit_skill
from run_capability_pilot import read, sha, study
from v28_rsi.additive_io import durable_save as save

RUN='who184_relation_recovery_105'


def main():
    prior=study(trial.RUN)
    assert read(prior/'STATUS.json')['stage']=='complete'
    assert not read(prior/'PILOT_RESULTS.json')['full_unlocked']
    out=study(RUN)
    out.mkdir()
    migration=read(prior/'MIGRATION.json')
    raw=read(prior/'learner_0'/'RESULT.json')
    ancestor=migration['ancestor']
    child=edit_skill(ancestor,raw)
    assert child['relation']!=ancestor['relation'] and child['reader']==ancestor['reader']
    rows=read(prior/'COHORT.json')
    by_id={r['case']:r for r in rows}
    split=read(prior/'SPLIT.json')
    lineage=DraftLedger.restore(read(prior/'LINEAGE.json'))
    parent=lineage.parent('attribution')
    original_node=next(n for n in lineage.nodes if n['proposal'].get('raw')==raw)
    node=lineage.record(family='attribution',proposal={'recovered_node_id':original_node['id'],
        'raw':raw,'edit_base_id':migration['ancestor_node_id']},
        skill=child,feedback={},parent_id=parent['id'],split='train',round_index=len(lineage.nodes))
    files=['COHORT.json','SPLIT.json','LINEAGE.json','MIGRATION.json','learner_0/RESULT.json',
        'admission_fixed/PREDICTIONS.json','confirmation_fixed/PREDICTIONS.json']
    code={Path(__file__).resolve(),*(trial.HERE.parent/p for p in read(prior/'PROTOCOL.json')['code'])}
    for path in sorted(code):
        dest=out/'code_snapshot'/path.relative_to(trial.HERE.parent)
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(path.read_bytes())
    save(out/'PROTOCOL.json',{'source':prior.name,'pins':{f:sha(prior/f) for f in files},
        'code':{str(p.relative_to(trial.HERE.parent)):sha(p) for p in sorted(code)},
        'new_development_call_cap':32,'new_development_token_cap':700000,
        'criterion':'Same fixed admission/confirmation receipts and candidate call/read limits. Recovery of a previously blocked edit, not fresh policy search. Full only after both gates pass.'})
    save(out/'CANDIDATE_FROZEN.json',node)
    session=trial.HERE/'RESEARCH_SESSION_2026-11-05.json'
    assert read(session).get('active_paid_run') is None
    trial.load_config()
    assert trial.os.environ.get('DEEPSEEK_MODEL','deepseek-flash')=='deepseek-flash'
    assert trial.os.environ.get('DEEPSEEK_API_BASE','https://api.deepseek.com').rstrip('/')=='https://api.deepseek.com'
    save(out/'STARTED.json',{'pid':trial.os.getpid(),'no_auto_restart':True})
    save(session,dict(read(session),active_paid_run=RUN,no_active_paid_queue=False))
    try:
        trial.install()
        transport=trial.previous.shared.transport.transport
        transport.MAX_CALLS=32
        transport.MAX_TOKENS=700000
        gate=trial.install_io_safety()(out)
        save(out/'STATUS.json',{'stage':'pilot_running'})
        reports={}
        for phase in ('admission','confirmation'):
            subset=[by_id[k] for k in split[phase]]
            fixed=prior/(phase+'_fixed')
            p=fixed/'PREDICTIONS.json'
            assert sha(p)==read(fixed/'PREDICTIONS_FROZEN.json')['sha256']
            after=trial.collect(out/phase,gate,subset,child)
            report=trial.compare(subset,read(p),after)
            reports[phase]=report
            if not (report['gained']>0 and report['lost']==0 and not gate.stop and
                    (report['changed_relation_hypotheses'] or report['changed_actual_read_routes'])):
                break
        passed='confirmation' in reports and reports['confirmation']['gained']>0 and not reports['confirmation']['lost'] and not gate.stop and (
            reports['confirmation']['changed_relation_hypotheses'] or reports['confirmation']['changed_actual_read_routes'])
        lineage.nodes[-1]['feedback']=reports
        save(out/'LINEAGE.json',lineage.snapshot())
        save(out/'PILOT_RESULTS.json',{'phases':reports,'full_unlocked':bool(passed)})
        if passed:
            transport.MAX_CALLS=gate.calls+552
            transport.MAX_TOKENS=gate.tokens+gate.reserved+8500000
            save(out/'STATUS.json',{'stage':'full_running','n':184})
            trial.full(out,gate,rows,child)
        save(out/'STATUS.json',{'stage':'complete','full_executed':bool(passed),'batch_stop':gate.stop})
    except BaseException as exc:
        save(out/'STATUS.json',{'stage':'worker_failed','error':str(exc)})
        raise
    finally:
        save(session,dict(read(session),active_paid_run=None,no_active_paid_queue=True))


if __name__=='__main__':
    main()
