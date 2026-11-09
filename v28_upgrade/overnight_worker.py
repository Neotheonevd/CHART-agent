"""One local, checkpointed queue; no autonomous budget expansion or retries.

The chat heartbeat interprets completed results and adds justified next jobs.
This worker only executes predeclared jobs and guards the overnight deadline.
"""
import argparse
import ctypes
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from run_attribution import HERE, save


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--queue', default=str(HERE / 'OVERNIGHT_QUEUE.json'))
    args = p.parse_args()
    queue_path = Path(args.queue).resolve()
    lock = HERE / 'OVERNIGHT_WORKER.lock'
    # Exclusive lock is intentionally NOT automatically broken on crash. The
    # supervising chat must inspect the recorded PID and ledgers before recovery.
    with lock.open('x', encoding='utf-8') as stream:
        json.dump({'pid': os.getpid(), 'started': datetime.now().astimezone().isoformat()}, stream)
    try:
        if os.name == 'nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        while True:
            queue = json.loads(queue_path.read_text(encoding='utf-8'))
            deadline = datetime.fromisoformat(queue['stop_new_experiments_at'])
            now = datetime.now(deadline.tzinfo)
            if now >= deadline:
                save(HERE / 'OVERNIGHT_WORKER_STATUS.json', {'status': 'deadline_reached',
                     'pid': os.getpid(), 'updated': now.isoformat(), 'new_requests_allowed': False})
                break
            pending = next((j for j in queue['jobs'] if j['status'] == 'pending'), None)
            if pending is None:
                save(HERE / 'OVERNIGHT_WORKER_STATUS.json', {'status': 'waiting_for_next_reviewed_job',
                     'pid': os.getpid(), 'updated': now.isoformat()})
                time.sleep(15)
                continue
            run = pending['run']
            if (HERE / 'studies' / run).exists():
                pending.update(status='blocked_existing_run', reason='Inspect existing ledgers; do not restart automatically.')
                save(queue_path, queue)
                continue
            cmd = [queue['python'], '-X', 'utf8', '-B', str(HERE / pending['script'])] + pending['args']
            pending.update(status='running', started=now.isoformat(), supervisor_pid=os.getpid())
            save(queue_path, queue)
            log_path = HERE / 'night_logs' / (run + '.log')
            log_path.parent.mkdir(exist_ok=True)
            with log_path.open('x', encoding='utf-8') as log:
                proc = subprocess.Popen(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                                        env=dict(os.environ, PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1'))
                save(HERE / 'OVERNIGHT_WORKER_STATUS.json', {'status': 'running', 'run': run,
                     'pid': os.getpid(), 'child_pid': proc.pid, 'log': str(log_path),
                     'updated': now.isoformat(), 'deadline': deadline.isoformat()})
                code = proc.wait()
            # Re-read to preserve jobs added by a heartbeat during this run.
            queue = json.loads(queue_path.read_text(encoding='utf-8'))
            finished = next(j for j in queue['jobs'] if j['run'] == run)
            finished.update(status='complete' if code == 0 else 'failed', returncode=code,
                 ended=datetime.now(deadline.tzinfo).isoformat())
            save(queue_path, queue)
    finally:
        if os.name == 'nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
