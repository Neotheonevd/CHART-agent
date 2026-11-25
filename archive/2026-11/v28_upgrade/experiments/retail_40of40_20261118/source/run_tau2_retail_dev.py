"""Frozen Retail training-only native pilot; no Telecom skills imported."""
import sys, shutil
from pathlib import Path
from random import Random
import run_tau2_retail_native_engine as engine
import run_tau2_gap_full as budget

live = engine.live
OUT = live.HERE / 'studies/tau2_retail_dev_judge_20261117'
DATA = live.TAU2 / 'data/tau2/domains/retail'

def register(arms):
    assert not arms

def configure():
    from tau2.evaluator import evaluator_nl_assertions as nl
    nl.DEFAULT_LLM_NL_ASSERTIONS = live.MODEL
    nl.DEFAULT_LLM_NL_ASSERTIONS_ARGS = {'temperature':0}
    nl.generate = live.dispatch('judge', nl.generate)
    # Validate official judge cardinality rather than accepting all([]).
    original = nl.NLAssertionsEvaluator.evaluate_nl_assertions
    def checked(cls, trajectory, nl_assertions):
        checks = original(trajectory, nl_assertions)
        if len(checks) != len(nl_assertions) or sorted(c.nl_assertion for c in checks) != sorted(nl_assertions):
            raise ValueError('Incomplete or mismatched NL assertion verdicts')
        return checks
    nl.NLAssertionsEvaluator.evaluate_nl_assertions = classmethod(checked)
    live.DATA = DATA
    engine.METHODS = ('llm_agent',)
    engine.CERI = ()
    budget.OUT = OUT
    budget.MAX_CALLS = 960
    budget.MAX_TOKENS = 6_000_000
    budget.MAX_PEAK_NANOS = 2_000_000_000
    live.Transport = budget.BudgetedTransport

def prepare():
    from tau2.data_model.tasks import Task
    if (OUT/'PROTOCOL.json').exists():
        raise RuntimeError('Already frozen')
    splits = live.read(DATA/'split_tasks.json')
    sample = list(splits['train'])
    Random(20261117).shuffle(sample)
    sample = sample[:8]
    assert not set(sample) & set(splits['test'])
    tasks = {x['id']: x for x in live.read(DATA/'tasks.json')}
    for key in sample:
        Task.model_validate(tasks[key])
    old = live.read(live.HERE/'studies/tau2_carrier_full114_20261116/PROTOCOL.json')
    sources = [Path(__file__), Path(engine.__file__), Path(budget.__file__), Path(live.__file__)]
    sources += list((live.HERE/'v28_rsi').glob('tau2_*.py'))
    sources += [DATA/x for x in ('tasks.json','split_tasks.json','policy.md','db.json')]
    protocol = {k:old[k] for k in ('paired_seed','max_steps','calls_per_role_per_case','tokens_per_role_per_case')}
    protocol.update(domain='retail', arms=['llm_agent'], sample=sample,
        scope='Eight seeded train tasks: native end-to-end development baseline, not CERI or test results',
        model=live.MODEL, judge=live.MODEL, endpoint=live.BASE, test_tasks_reserved=len(splits['test']),
        judge_protocol='Official NL assertion prompt; DeepSeek substitute; separately metered; exact assertion coverage required; no retry',
        batch_call_cap=960, batch_token_cap=6000000, peak_price_budget_usd=2,
        retry='No automatic retries; preserve UNKNOWN receipts; budget failures retained',
        pins={str(x.resolve()):live.sha(x) for x in sources})
    for x in sources:
        if x.suffix=='.py':
            target=OUT/'SOURCE_SNAPSHOT'/x.name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(x,target)
    live.durable_save(OUT/'PROTOCOL.json',protocol)
    live.durable_save(OUT/'OFFLINE.json',dict(validated_tasks=8, train_test_disjoint=True,
        domain='retail', imported_telecom_skills=False, model_calls=0))
    print('Frozen Retail train-only native pilot: 8 tasks, 960 calls / 6M tokens / $2 ceilings',flush=True)

if __name__=='__main__':
    configure()
    if sys.argv[1]=='prepare': prepare()
    else: engine.execute(destination=OUT,revision=sys.modules[__name__])
