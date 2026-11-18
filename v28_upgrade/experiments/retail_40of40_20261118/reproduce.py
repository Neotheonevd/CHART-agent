"""Verify the frozen Retail artifact or prepare and run a fresh native evaluation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from types import ModuleType


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'source'
RECORDS = ROOT / 'records'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_files(root, pins):
    for name, digest in pins.items():
        path = root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Frozen input differs: {path}')


def audit():
    pins = read(RECORDS / 'INPUT_SHA256.json')
    protocol = read(RECORDS / 'PROTOCOL.json')
    check_files(ROOT, pins['source'])
    for name, expected in (('RESULTS.json', 40), ('BASELINE_RESULTS.json', 39)):
        rows = read(RECORDS / name)['rows']
        if [row['task_id'] for row in rows] != protocol['sample']:
            raise ValueError(f'Task order differs: {name}')
        if sum(row['success'] for row in rows) != expected or not all(row['scored'] for row in rows):
            raise ValueError(f'Unexpected recorded scores: {name}')
        print(f"{name} {expected}/{len(rows)}, {sum(row['tokens'] for row in rows):,} tokens")
    return pins, protocol


def load_native_runner(tau2_root):
    os.environ['TAU2_DATA_DIR'] = str(tau2_root / 'data')
    os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
    sys.path[:0] = [str(SOURCE), str(tau2_root / 'src')]
    # The host helper only loads credentials. Portable runs read the environment.
    config = ModuleType('run_attribution')
    config.load_config = lambda: None
    sys.modules['run_attribution'] = config
    import run_retail_v12_verification
    return run_retail_v12_verification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tau2-root', type=Path)
    parser.add_argument('--run', metavar='NEW_RUN_LABEL', help='Start a fresh, metered DeepSeek run')
    args = parser.parse_args()
    pins, protocol = audit()
    if args.tau2_root is None:
        if args.run:
            parser.error('--run requires --tau2-root')
        return
    tau2_root = args.tau2_root.resolve()
    check_files(tau2_root, pins['tau2_root'])
    runner = load_native_runner(tau2_root)
    if args.run is None:
        print('Native input pins and agent import verified')
        return
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.run):
        parser.error('Use a run label containing letters, digits, underscores or hyphens')
    if not os.environ.get('DEEPSEEK_API_KEY'):
        parser.error('Set DEEPSEEK_API_KEY in the environment')
    dev = runner.previous.previous.baseline.dev
    dev.DATA = tau2_root / 'data/tau2/domains/retail'
    runner.OUT = SOURCE / 'studies' / args.run
    output = runner.OUT / 'full40'
    output.mkdir(parents=True, exist_ok=False)
    if not runner.live.REGISTRY.exists():
        with runner.live.REGISTRY.open('x', encoding='utf-8') as stream:
            json.dump({'active_paid_run': None, 'no_active_paid_queue': True}, stream)
    protocol['pins'] = {str(ROOT / name): digest for name, digest in pins['source'].items()}
    protocol['pins'].update({str(tau2_root / name): digest for name, digest in pins['tau2_root'].items()})
    runner.live.durable_save(output / 'PROTOCOL.json', protocol)
    runner.execute('full40')


if __name__ == '__main__':
    main()
