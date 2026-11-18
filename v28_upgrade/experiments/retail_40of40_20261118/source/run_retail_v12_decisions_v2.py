"""Run the two decision-boundary regressions and the unchanged Retail test-40."""

import copy
import shutil
import subprocess
import sys
from pathlib import Path

import run_retail_v12 as previous
from v28_rsi import retail_decision_boundaries_v2


live = previous.live
OUT = live.HERE / 'studies/retail_v12_decisions_v2'
ARM = 'ceri_retail_v12_decisions_v2'
TARGET = ['38']
STAGES = ('targeted', 'full40')


def register(arms):
    assert not arms


def factory(tools, domain_policy, llm, llm_args, **_):
    return retail_decision_boundaries_v2.RetailDecisionBoundaryAgent(
        tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args,
    )


def prepare():
    if (OUT / 'STATUS.json').exists():
        raise RuntimeError('The decision comparison is already frozen')
    frozen = live.read(previous.OUT / 'PROTOCOL.json')
    for stage in STAGES:
        protocol = copy.deepcopy(frozen)
        protocol.update(arms=[ARM], sample=TARGET if stage == 'targeted' else frozen['sample'],
                        scope='Development regression from Retail v12 on identical task order')
        if stage == 'targeted':
            protocol.update(batch_call_cap=240, batch_token_cap=2_400_000, peak_price_budget_usd=0.5)
        for path in (Path(__file__), Path(retail_decision_boundaries_v2.__file__)):
            protocol['pins'][str(path.resolve())] = live.sha(path)
        for name, digest in protocol['pins'].items():
            path = Path(name)
            if live.sha(path) != digest:
                raise RuntimeError(f'Frozen v12 source differs: {path}')
            if path.suffix == '.py':
                snapshot = OUT / stage / 'SOURCE_SNAPSHOT'
                snapshot.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, snapshot / path.name)
        live.durable_save(OUT / stage / 'PROTOCOL.json', protocol)
    live.durable_save(OUT / 'STATUS.json', {'stage': 'frozen'})


def execute(stage):
    from tau2.registry import registry

    dev = previous.baseline.dev
    dev.configure()
    registry.register_agent_factory(factory, ARM)
    dev.engine.METHODS = (ARM,)
    dev.engine.CERI = ()
    destination = OUT / stage
    protocol = live.read(destination / 'PROTOCOL.json')
    dev.budget.OUT = destination
    dev.budget.MAX_CALLS = protocol['batch_call_cap']
    dev.budget.MAX_TOKENS = protocol['batch_token_cap']
    dev.budget.MAX_PEAK_NANOS = round(protocol['peak_price_budget_usd'] * 1e9)
    dev.engine.execute(destination=destination, revision=sys.modules[__name__])


def queue():
    with (OUT / 'QUEUE_LOCK').open('x') as lock:
        lock.write('single launch')
    for stage in STAGES:
        live.durable_save(OUT / 'STATUS.json', {'stage': 'running', 'batch': stage})
        destination = OUT / stage
        with (destination / 'stdout.log').open('x') as out, (destination / 'stderr.log').open('x') as err:
            process = subprocess.run(
                [sys.executable, '-X', 'utf8', '-B', __file__, stage],
                cwd=live.HERE, stdout=out, stderr=err,
            )
        rows = live.read(destination / 'RESULTS.json')['rows'] if process.returncode == 0 else []
        passed = ([row['task_id'] for row in rows if row['scored'] and row['success']] == TARGET
                  if stage == 'targeted' else len(rows) == 40)
        if not passed:
            live.durable_save(OUT / 'STATUS.json', {
                'stage': 'blocked', 'batch': stage, 'completed_tasks': len(rows),
                'returncode': process.returncode,
            })
            return
    live.durable_save(OUT / 'STATUS.json', {'stage': 'complete', 'completed_tasks': len(rows)})


if __name__ == '__main__':
    phase = sys.argv[1]
    if phase == 'prepare':
        prepare()
    elif phase == 'queue':
        queue()
    elif phase in STAGES:
        execute(phase)
    else:
        raise SystemExit(f'Unknown phase {phase}')
