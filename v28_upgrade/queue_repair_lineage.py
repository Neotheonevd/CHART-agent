"""Start the sealed skill-inheritance pilot after Who&When finishes."""
import json
import os
import time

from run_attribution import HERE
from run_capability_pilot import read, sha, study
from run_v28_lineage_upgrade import execute, verify
from v28_rsi.additive_io import durable_save as save


def main():
    out = study('v28_lineage_96')
    attribution = study('who184_evidence_95')
    session = HERE / 'RESEARCH_SESSION_2026-11-05.json'
    verify(out)
    with (out / 'QUEUE_STARTED.json').open('x', encoding='utf-8') as handle:
        json.dump({'pid': os.getpid(), 'no_auto_restart': True}, handle)
    status = out / 'QUEUE_STATUS.json'
    save(status, {'stage': 'waiting_for_attribution', 'predecessor': attribution.name, 'n': 12})
    try:
        while True:
            prior = read(attribution / 'QUEUE_STATUS.json')
            if prior['stage'] == 'failed':
                raise RuntimeError('Attribution failed; repair lineage has not dispatched')
            if prior['stage'] == 'complete' and read(session).get('active_paid_run') is None:
                break
            time.sleep(30)
        assert not read(attribution / 'RESULTS.json')['batch_stop']
        assert read(attribution / 'PREDICTIONS_FROZEN.json')['sha256'] == sha(attribution / 'PREDICTIONS.json')
        save(status, {'stage': 'dispatching', 'n': 12})
        execute(out.name)
        save(status, {'stage': 'complete', 'n': 12})
    except BaseException as exc:
        if read(session).get('active_paid_run') == out.name:
            save(session, dict(read(session), active_paid_run=None, no_active_paid_queue=True))
        save(status, {'stage': 'failed', 'error': str(exc), 'no_auto_restart': True})
        raise


if __name__ == '__main__':
    main()
