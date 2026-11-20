"""Keep the existing one-check guard across the source's bound-app wording."""
from pathlib import Path
import sys
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
import importlib

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE.parent / 'tau2_permission_completeness_v2_20261117'))
import integration
from integration import ROOT, N, load, sha
from v28_rsi.tau2_persistent_repair import PERMISSION_CHECK
sys.path.insert(0, str(CODE.parent / 'tau2_unanswered_check_20261117'))
import bounded_followup


def same_check(text, name):
    if text == integration.planner.QUESTIONS[name]:
        return True
    return name == 'permissions' and text == PERMISSION_CHECK


source = bounded_followup.SOURCE.replace(bounded_followup.OLD_GUARD, bounded_followup.NEW_GUARD)
OLD = 'm.content == QUESTIONS[name]'
assert source.count(OLD) == 1
source = source.replace(OLD, 'same_check(m.content, name)')
namespace = {**vars(integration.checks), 'revision_for': integration.revision_for, 'same_check': same_check}
exec(compile(source, str(Path(__file__)), 'exec'), namespace)
next_check = namespace['next_check']


@contextmanager
def active():
    with integration.active(unanswered=True), ExitStack() as stack:
        modules = [importlib.import_module(name) for name in bounded_followup.BINDINGS]
        old = integration.checks.next_check
        assert all(module.next_check is old for module in modules)
        for module in modules:
            stack.enter_context(patch.object(module, 'next_check', next_check))
        yield


def stopped_public_history():
    """Test/diagnostic fixture only, never consulted by the inference rule."""
    out = ROOT / 'runs/tau2_permission_completeness114_live_20261117_01'
    audit = load(out / 'STOP_AUDIT.json')
    assert audit['passed'] and audit['known_budget_failures'] == 1
    for name, pin in load(out / 'STOP_STUDY_FROZEN.json')['files'].items():
        assert sha(out / name) == pin
    folder = out / audit['stopped_case']['case']
    rows = load(folder / 'LAST_TRAJECTORY.json')['messages']
    classes = {'assistant': N.messages.AssistantMessage, 'user': N.messages.UserMessage, 'tool': N.messages.ToolMessage}
    return integration.visible_messages([classes[row['role']].model_validate(row) for row in rows])
