"""Freeze the official Telecom small cohort and reconstruct the deployment checkpoint from prior feedback."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'telecom_learning_20261119'))
from continue_study import HIST, ROOT, SHARED, FULL, original, load, save, sha
from order_trial import OUT as TRAINING, PRIOR, verified as checked_training_inputs
from small_frame import fingerprint
import run_native as stock
from tau2.domains.telecom.environment import get_tasks_small

OUT = ROOT / 'runs/tau2_telecom_transfer20_20261119_01'
INPUTS = OUT / 'inputs'
ARMS = ('stock', 'empty', 'transfer', 'no_quota_reuse', 'no_carrier', 'no_apn', 'no_residual_switch')
PARENTS = {'empty':'stock', 'transfer':'empty', **{a:'transfer' for a in ARMS[3:]}}
OLD_DATA = HIST / 'src/tau2_v012_40f46d35/data/tau2/domains/telecom/tasks_small.json'


def rebuild_training():
    _, rows = checked_training_inputs()
    pairs = load(TRAINING / 'PAIRS.json')
    checks = load(TRAINING / 'CHECKS.json')
    assert load(TRAINING / 'LIVE_DONE.json')['pairs_sha256'] == sha(TRAINING / 'PAIRS.json')
    assert checks['native_replays'] == 228 and checks['sha256']['CASES.json'] == sha(TRAINING / 'CASES.json')
    audited = load(TRAINING / 'CASES.json')
    stream = original.fresh_stream()
    for row, pair, audit in zip(rows, pairs, audited, strict=True):
        assert row['case'] == pair['case'] == audit['case']
        cp = original.checkpoint(TRAINING / row['case'] / FULL)
        assert original.digest(cp['after']) == audit[FULL]['after_hash']
        original.advance(stream, cp, row['index'], True)
    assert len(pairs) == len(stream.seen) == 114
    policy = stream.policy_hash
    history_size = len(stream.execution)
    stream.execution.clear()
    stream.current_graphs.clear()
    assert policy == stream.policy_hash == pairs[-1][FULL]['policy_after']
    save(OUT / 'DEPLOYMENT_STATE.json', original.snapshot(stream))
    return dict(training_cases=114, policy_sha256=policy, state_sha256=sha(OUT / 'DEPLOYMENT_STATE.json'),
                training_pairs_sha256=sha(TRAINING / 'PAIRS.json'), training_checks_sha256=sha(TRAINING / 'CHECKS.json'),
                training_order_case_ids_sha256=original.digest([r['case'] for r in rows]),
                removed_training_execution_records=history_size, training_order_manifest=sha(TRAINING / 'PROTOCOL.json'),
                quota_witnesses=stream.diagnostic_routes['verified_line']['reuse_quota']['tasks'],
                carrier_witnesses=sorted(stream.carrier_witnesses), apn_witnesses=sorted(stream.apn_witnesses),
                residual_switches=stream.active_switches)


def make_cohort():
    raw = load(PRIOR / 'official_split/tasks.json'); definitions = raw['tasks'] if isinstance(raw,dict) else raw
    splits = load(PRIOR / 'official_split/split_tasks.json')
    small = set(splits['small']); base = set(splits['base'])
    blocked_states = {fingerprint(t) for t in definitions if t['id'] in base}
    later = [t for t in definitions if t['id'] in small]
    assert later == load(OLD_DATA) and len(later) == 20 and len(base) == 114 and not base & small
    cohort = []
    env = original.N.get_environment()
    for ordinal, (definition, task) in enumerate(zip(later, get_tasks_small(), strict=True),1):
        assert task == original.N.Task.model_validate(definition)
        state = fingerprint(definition); assert state not in blocked_states
        case = 'task_' + sha256(task.id.encode()).hexdigest()[:16]
        folder = INPUTS / case
        safe = stock.inference_task(task).model_copy(update={'id':case})
        assert safe.description is safe.ticket is safe.evaluation_criteria is None
        assert safe.initial_state == task.initial_state and safe.user_scenario == task.user_scenario
        a,u = stock.participants(safe,env); c,v = original.A.participants(safe,env)
        assert a.system_prompt == c.system_prompt and u.system_prompt == v.system_prompt
        assert task.id not in a.system_prompt and task.id not in u.system_prompt
        save(folder/'INFERENCE_TASK.json', safe.model_dump(mode='json'))
        save(folder/'EVALUATOR_PRIVATE_TASK.json', task.model_dump(mode='json'))
        cohort.append(dict(ordinal=ordinal, index=114+ordinal-1, case=case, initial_state_sha256=state,
                           inference_sha256=sha(folder/'INFERENCE_TASK.json'), evaluator_sha256=sha(folder/'EVALUATOR_PRIVATE_TASK.json'),
                           opening_prompts_sha256=original.digest([a.system_prompt,u.system_prompt])))
    assert len({r['case'] for r in cohort}) == 20 and len({r['initial_state_sha256'] for r in cohort}) == 19
    return cohort


def plan():
    OUT.mkdir(parents=True,exist_ok=False)
    training = rebuild_training()
    cohort = make_cohort()
    protocol = dict(cases=cohort, arms=list(ARMS), reference=PARENTS, training=training,
        native=load(TRAINING/'PROTOCOL.json')['native'], native_source=original.code_pins(),
        code={name:sha(HERE/name) for name in ('protocol.py','trial.py')},
        native_revision='40f46d3540dc95aca145ddecb0464fdd9a1e8c15', later_revision='937fe68bbcc41b81dd1471dea385224ae0662148',
        inputs=dict(older_small=sha(OLD_DATA),later_tasks=sha(PRIOR/'official_split/tasks.json'),later_split=sha(PRIOR/'official_split/split_tasks.json')),
        sampling='Every official telecom_small task, same 20 full task definitions and loader order at both pinned revisions. Reuse the same earlier native executor as the 114 training tasks. No screening by outcomes. Twenty tasks represent 19 initialization fingerprints.',
        deployment='Train once on the already audited alternate traversal of base114. Rebuild its feedback in that order before the first small run. Drop historical execution and transient graphs. Start each small case with the same checkpoint and never write back small-task feedback. Stock uses the original native agent. Empty uses identical corrected CERI with empty memory.',
        ablations={'no_quota_reuse':'Disable the learned same-line quota receipt reuse function only.', 'no_carrier':'Disable the learned carrier validation flag, retaining all witness evidence.', 'no_apn':'Disable the learned APN validation flag only.', 'no_residual_switch':'Clear learned residual switches only.'},
        measurement='Native ALL successes, attempts, scored and unresolved per20 for each arm. Report common-pair wins and losses, logical calls, tokens, tools, planner actions and distinct source tasks. Primary contrasts transfer vs empty (learned state), empty vs stock (whole static agent), and each removal vs transfer. A zero score difference at ceiling does not establish learning-related accuracy gain.',
        reuse='Stock starts from zero replies for each case. Within a task each other arm consumes only the declared parent prefix on identical requests, native messages, actions, tool responses and database states. All logical calls consume the same caps. After first difference all suffix outputs are freshly sampled. No cache reentry or cross-case reuse.',
        failure='No retries of unknown or dispatched requests. A non-scored branch is reported and its direct descendants do not run; independent cases may finish. No filtering of failed tasks.',
        environment_seed=300, provider_seed=None, offline_verification='Re-execute every scored arm and its official evaluator, verify every transition, wire receipt, budget and the immutable deployment state.',
        actual_cost_cny=None)
    save(OUT/'PROTOCOL.json',protocol)
    save(OUT/'PROTOCOL_FROZEN.json',dict(sha256=sha(OUT/'PROTOCOL.json')))
    print('Frozen 20 tasks, 19 initial states, 7 arms, reconstructed 114 training updates.',flush=True)


def verified():
    protocol=load(OUT/'PROTOCOL.json')
    assert sha(OUT/'PROTOCOL.json') == load(OUT/'PROTOCOL_FROZEN.json')['sha256']
    assert protocol['code'] == {name:sha(HERE/name) for name in ('protocol.py','trial.py')}
    assert protocol['native_source'] == original.code_pins()
    assert sha(OUT/'DEPLOYMENT_STATE.json') == protocol['training']['state_sha256']
    assert list(ARMS) == protocol['arms'] and PARENTS == protocol['reference']
    return protocol


def starting_state(arm):
    stream=original.fresh_stream()
    if arm in ('stock','empty'):
        return stream
    stored=load(OUT/'DEPLOYMENT_STATE.json')
    vars(stream).update(original.unpack(stored['state']))
    assert original.snapshot(stream) == stored and not stream.execution and not stream.current_graphs
    if arm=='no_carrier':
        assert stream.carrier_validated; stream.carrier_validated=False
    if arm=='no_apn':
        assert stream.apn_validated; stream.apn_validated=False
    if arm=='no_residual_switch':
        assert stream.active_switches; stream.active_switches={}
    assert len(stream.seen)==114
    return stream
