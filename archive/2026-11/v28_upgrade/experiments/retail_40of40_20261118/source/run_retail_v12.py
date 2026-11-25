"""Retail test-40 with stock generation and source-bound repair checks."""

import copy
import shutil
import sys
from pathlib import Path

import run_retail_test40 as baseline
from v28_rsi import retail_local_repair


live = baseline.live
OUT = live.HERE / 'studies/retail_v12/full40'
ARM = 'ceri_retail_local_repair_v12'


def register(arms):
    assert not arms


def factory(tools, domain_policy, llm, llm_args, **_):
    return retail_local_repair.RetailLocalRepairAgent(
        tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args,
    )


def prepare():
    if (OUT / 'PROTOCOL.json').exists():
        raise RuntimeError('Retail v12 is already frozen')
    sources = live.read(live.HERE / 'studies/retail_v11/full40/PROTOCOL.json')
    protocol = copy.deepcopy(sources)
    protocol.update(
        arms=[ARM], scope='Development regression on the same official Retail test-40',
        learning='No cross-task skill updates. Stock prompt and narrowly scoped pre-write repair checks.',
    )
    for file in (Path(__file__), Path(retail_local_repair.__file__),
                 Path(retail_local_repair.llm_agent.__file__)):
        protocol['pins'][str(file.resolve())] = live.sha(file)
    for name, digest in protocol['pins'].items():
        path = Path(name)
        if live.sha(path) != digest:
            raise RuntimeError(f'Frozen source differs: {path}')
        if path.suffix == '.py':
            snapshot = OUT / 'SOURCE_SNAPSHOT'
            snapshot.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, snapshot / path.name)
    live.durable_save(OUT / 'PROTOCOL.json', protocol)


def execute():
    from tau2.registry import registry

    dev = baseline.dev
    dev.configure()
    registry.register_agent_factory(factory, ARM)
    dev.engine.METHODS = (ARM,)
    dev.engine.CERI = ()
    dev.budget.OUT = OUT
    protocol = live.read(OUT / 'PROTOCOL.json')
    dev.budget.MAX_CALLS = protocol['batch_call_cap']
    dev.budget.MAX_TOKENS = protocol['batch_token_cap']
    dev.budget.MAX_PEAK_NANOS = round(protocol['peak_price_budget_usd'] * 1e9)
    with (OUT / 'QUEUE_LOCK').open('x') as lock:
        lock.write('single launch')
    dev.engine.execute(destination=OUT, revision=sys.modules[__name__])


if __name__ == '__main__':
    match sys.argv[1]:
        case 'prepare':
            prepare()
        case 'full40':
            execute()
        case phase:
            raise SystemExit(f'Unknown phase {phase}')
