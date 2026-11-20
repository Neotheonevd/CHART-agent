"""Permit one focused check after an unanswered broad diagnostic question."""
import importlib
import inspect
import sys
from contextlib import contextmanager, ExitStack
from pathlib import Path
from unittest.mock import patch

OWN = Path(__file__).resolve().parent
sys.path.insert(0, str(OWN.parent / 'tau2_full_ceri_types_20261117'))
from adapter import N, ROOT, load, sha, visible_messages
from v28_rsi import tau2_pre_escalation_check as original

OLD_GUARD = 'if prior_question >= 0 and not (state in ("partial", "pending") and position > prior_question):'
NEW_GUARD = 'if prior_question >= 0 and state is not None and not (state in ("partial", "pending") and position > prior_question):'
SOURCE = inspect.getsource(original.next_check)
assert SOURCE.count(OLD_GUARD) == 1
namespace = dict(vars(original))
exec(compile(SOURCE.replace(OLD_GUARD, NEW_GUARD), str(Path(__file__).resolve()), 'exec'), namespace)
next_check = namespace['next_check']

BINDINGS = (
    'v28_rsi.tau2_pre_escalation_check',
    'v28_rsi.tau2_dialogue_recovery_actor',
    'v28_rsi.tau2_directional_learning',
    'v28_rsi.tau2_persistent_repair',
    'v28_rsi.tau2_residual_graph_rsi',
)


@contextmanager
def active():
    """Only replace the five existing call bindings, never frozen source files."""
    modules = [importlib.import_module(name) for name in BINDINGS]
    old = original.next_check
    assert all(module.next_check is old for module in modules)
    with ExitStack() as stack:
        for module in modules:
            stack.enter_context(patch.object(module, 'next_check', next_check))
        yield


def recorded_public_prefix():
    """Regression fixture only; no task ID is used in the candidate rule."""
    case = ROOT / 'runs/tau2_full_ceri114_compat_20261117_01/task_d9c7ca300a94fcf5'
    path = case / 'full_learning/LIVE_TRAJECTORY.json'
    frozen = load(case / 'PAIR_FROZEN.json')
    pins = {key.replace('\\', '/'): value for key, value in frozen['files'].items()}
    assert sha(path) == pins['full_learning/LIVE_TRAJECTORY.json']
    rows = load(path)
    cut = next(i for i, row in enumerate(rows) if row['role'] == 'assistant'
               and any(call['name'] == 'transfer_to_human_agents' for call in row.get('tool_calls') or []))
    classes = {'assistant': N.messages.AssistantMessage, 'user': N.messages.UserMessage,
               'tool': N.messages.ToolMessage, 'system': N.messages.SystemMessage}
    return visible_messages([classes[row['role']].model_validate(row) for row in rows[:cut]])
