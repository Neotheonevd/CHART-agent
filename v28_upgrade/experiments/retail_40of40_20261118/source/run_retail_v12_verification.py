"""Evaluate the move-aware verification repair on the unchanged Retail protocol."""

import copy
import shutil
import sys
from pathlib import Path

import run_retail_v12_decisions_v2 as previous
from v28_rsi import retail_verification_repair
from v28_rsi import retail_decision_boundaries_v2


live = previous.live
OUT = live.HERE / 'studies/retail_v12_verification'
ARM = 'ceri_retail_v12_verification'
STAGES = ('targeted', 'full40')


def register(arms):
    assert not arms


def factory(tools, domain_policy, llm, llm_args, **_):
    return retail_verification_repair.RetailVerificationRepairAgent(
        tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args,
    )


def prepare():
    OUT.mkdir()
    frozen = live.read(previous.OUT / 'full40/PROTOCOL.json')
    for stage in STAGES:
        protocol = copy.deepcopy(frozen)
        protocol.update(arms=[ARM], scope='Development follow-up on the frozen Retail task order')
        if stage == 'targeted':
            protocol.update(sample=['39'], batch_call_cap=120, batch_token_cap=1_200_000,
                            peak_price_budget_usd=0.25)
        for path in (Path(__file__), Path(retail_verification_repair.__file__),
                     Path(retail_decision_boundaries_v2.__file__)):
            protocol['pins'][str(path.resolve())] = live.sha(path)
        snapshot = OUT / stage / 'SOURCE_SNAPSHOT'
        snapshot.mkdir(parents=True)
        for name, digest in protocol['pins'].items():
            path = Path(name)
            if live.sha(path) != digest:
                raise RuntimeError(f'Frozen Retail source differs: {path}')
            if path.suffix == '.py':
                shutil.copy2(path, snapshot / path.name)
        live.durable_save(OUT / stage / 'PROTOCOL.json', protocol)


def execute(stage):
    from tau2.registry import registry

    dev = previous.previous.baseline.dev
    dev.configure()
    registry.register_agent_factory(factory, ARM)
    dev.engine.METHODS = (ARM,)
    dev.engine.CERI = ()
    dev.budget.OUT = OUT / stage
    protocol = live.read(dev.budget.OUT / 'PROTOCOL.json')
    dev.budget.MAX_CALLS = protocol['batch_call_cap']
    dev.budget.MAX_TOKENS = protocol['batch_token_cap']
    dev.budget.MAX_PEAK_NANOS = round(protocol['peak_price_budget_usd'] * 1e9)
    with (dev.budget.OUT / 'QUEUE_LOCK').open('x') as lock:
        lock.write('single launch')
    dev.engine.execute(destination=dev.budget.OUT, revision=sys.modules[__name__])


if __name__ == '__main__':
    phase = sys.argv[1]
    if phase == 'prepare':
        prepare()
    elif phase in STAGES:
        execute(phase)
    else:
        raise SystemExit(f'Unknown phase {phase}')
