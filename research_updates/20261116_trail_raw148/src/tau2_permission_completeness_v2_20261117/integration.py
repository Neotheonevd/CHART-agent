"""One source-local change to conjunctive permission facts, with original routes."""
import importlib
import inspect
import sys
from pathlib import Path
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
from types import FunctionType

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE.parent / 'tau2_full_ceri_types_20261117'))
from adapter import ROOT, N, visible_messages, load, sha
from v28_rsi import tau2_dialogue_planner_feedback as planner
from v28_rsi import tau2_pre_escalation_check as checks
from permissions import observations, update, status, permission_evidence

ORIGINAL_FACTS = planner.report_facts
ORIGINAL_REVISION = planner.revision_for


def report_facts(text):
    facts = ORIGINAL_FACTS(text)
    facts.pop('permissions', None)
    states = {}
    update(states, text)
    if states:
        facts['permissions'] = status(states)
    return facts


OLD = r'''        if incoming.get("permissions") == "blocked":
            permission_grants.clear()
        elif incoming.get("permissions") == "partial" and not FUTURE.search(text):
            permission_grants.update(re.findall(r"\b(sms|storage)\b", text.lower()))
            if permission_grants == {"sms", "storage"}:
                incoming["permissions"] = "clear"'''
NEW = '''        if permission_update(permission_states, text):
            incoming["permissions"] = permission_status(permission_states)'''
source = inspect.getsource(ORIGINAL_REVISION)
assert source.count('    permission_grants = set()') == source.count(OLD) == 1
source = source.replace('    permission_grants = set()', '    permission_states = {}').replace(OLD, NEW)
namespace = {**vars(planner), 'report_facts': report_facts, 'permission_update': update, 'permission_status': status}
exec(compile(source, str(Path(__file__).resolve()), 'exec'), namespace)
revision_for = namespace['revision_for']

REVISION_BINDINGS = (
    'v28_rsi.tau2_dialogue_planner_feedback',
    'v28_rsi.tau2_pre_escalation_check',
    'v28_rsi.tau2_dialogue_recovery_actor',
    'v28_rsi.tau2_directional_learning',
)
FACT_BINDINGS = ('v28_rsi.tau2_dialogue_planner_feedback', 'v28_rsi.tau2_pending_blockers')


@contextmanager
def active(unanswered=False):
    modules = [importlib.import_module(name) for name in REVISION_BINDINGS]
    facts = [importlib.import_module(name) for name in FACT_BINDINGS]
    assert all(module.revision_for is ORIGINAL_REVISION for module in modules)
    assert all(module.report_facts is ORIGINAL_FACTS for module in facts)
    with ExitStack() as stack:
        for module in modules:
            stack.enter_context(patch.object(module, 'revision_for', revision_for))
        for module in facts:
            stack.enter_context(patch.object(module, 'report_facts', report_facts))
        stack.enter_context(patch.object(checks, 'permission_evidence', permission_evidence))
        if unanswered:
            sys.path.insert(0, str(CODE.parent / 'tau2_unanswered_check_20261117'))
            import bounded_followup
            follow = bounded_followup.next_check
            # The old one-line guard adapter captured its globals at import.
            # Bind the corrected revision explicitly, so the combination actually
            # consumes per-permission evidence at every existing call site.
            combined = FunctionType(follow.__code__, {**follow.__globals__, 'revision_for': revision_for},
                                    follow.__name__, follow.__defaults__, follow.__closure__)
            original_check = checks.next_check
            for name in bounded_followup.BINDINGS:
                module = importlib.import_module(name)
                assert module.next_check is original_check
                stack.enter_context(patch.object(module, 'next_check', combined))
        yield
