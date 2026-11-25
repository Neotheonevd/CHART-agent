"""Run the frozen 180-case comparison once the active pilot has exited."""
import json
import os
import time

from run_attribution import HERE
from run_capability_pilot import read, study
from run_repair_comparison import execute
from v28_rsi.additive_io import durable_save as save


def main():
    out = study('repair_full_180_94')
    predecessor = study('repair_fallback_93')
    session = HERE / 'RESEARCH_SESSION_2026-11-05.json'
    marker = out / 'QUEUE_STARTED.json'
    status = out / 'QUEUE_STATUS.json'
    with marker.open('x', encoding='utf-8') as handle:
        json.dump({'pid': os.getpid(), 'no_auto_restart': True}, handle)
    save(status, {'stage': 'waiting', 'predecessor': predecessor.name, 'n': 180})
    try:
        deadline = time.monotonic() + 4 * 3600
        while time.monotonic() < deadline:
            prior = read(predecessor / 'STATUS.json')
            active = read(session).get('active_paid_run')
            if prior['stage'] == 'worker_failed':
                raise RuntimeError('Predecessor failed; no parallel dispatch')
            if prior['stage'] == 'complete' and active is None:
                break
            time.sleep(20)
        else:
            raise TimeoutError('Predecessor not finished within four hours; no dispatch')
        save(status, {'stage': 'dispatching', 'predecessor': predecessor.name, 'n': 180})
        execute(out.name)
        save(status, {'stage': 'complete', 'n': 180, 'result': 'RESULTS.json'})
    except BaseException as exc:
        save(status, {'stage': 'failed', 'error': str(exc), 'no_auto_restart': True})
        raise


if __name__ == '__main__':
    main()
