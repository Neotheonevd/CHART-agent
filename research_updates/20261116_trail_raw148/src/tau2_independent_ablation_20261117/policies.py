"""Single mechanism removals, with the other mechanisms explicitly preserved.

The public per-permission observation parser is shared infrastructure. Removing
fact correction restores the upstream planner facts and graph evidence; it does
not secretly remove progress monitoring or the action selector at the same time.
These are engineering-mechanism ablations, not the core RSI/graph ablations.
"""
import sys
import importlib
from pathlib import Path
from contextlib import contextmanager, nullcontext, ExitStack
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

OWN = Path(__file__).resolve().parent
sys.path.insert(0, str(OWN.parent / 'tau2_permission_obligation_20261117'))
import obligation as O
P, I, B = O.P, O.P.I, O.P.B
ORIGINAL_PROBE = I.planner.propose_probe
ORIGINAL_CHECK = I.checks.next_check

FLAGS = {
    'full': (True, True, True, True),
    'no_permission_facts': (False, True, True, True),
    'no_unanswered_followup': (True, False, True, True),
    'no_progress_guard': (True, True, False, True),
    'no_permission_action': (True, True, True, False),
}
MECHANISMS = ('permission_facts', 'unanswered_followup', 'progress_guard', 'permission_action')


def build(name):
    facts, unanswered, guard, action = FLAGS[name]
    base_revision = I.revision_for if facts else I.ORIGINAL_REVISION

    def revision_for(history, goal):
        revision = base_revision(history, goal)
        receipt = P.progress_receipt(history)
        revision.permission_probe_progress = receipt
        revision.stalled_probes = ('permissions',) if guard and receipt['stalled'] else ()
        return revision

    source = B.SOURCE
    if unanswered:
        source = source.replace(B.OLD_GUARD, B.NEW_GUARD)
    anchor = '        position, state = facts.get(name, (-1, None))'
    assert source.count(anchor) == 1
    if guard:
        source = source.replace(anchor, '''        if name in getattr(revision, "stalled_probes", ()):
            continue
''' + anchor)
    namespace = {**vars(I.checks), 'revision_for': revision_for}
    exec(compile(source, str(Path(__file__).resolve()), 'exec'), namespace)
    check = namespace['next_check']
    if action:
        proxy = SimpleNamespace(next_check=check, revision_for=revision_for, I=I)
        check = FunctionType(O.next_check.__code__, {**O.next_check.__globals__, 'P': proxy},
                             O.next_check.__name__, O.next_check.__defaults__, O.next_check.__closure__)
    return revision_for, P.propose_probe if guard else ORIGINAL_PROBE, check


@contextmanager
def active(name):
    revision, probe, check = build(name)
    with (I.active(unanswered=False) if FLAGS[name][0] else nullcontext()), ExitStack() as stack:
        expected_revision = I.revision_for if FLAGS[name][0] else I.ORIGINAL_REVISION
        for module_name in I.REVISION_BINDINGS:
            module = importlib.import_module(module_name)
            assert module.revision_for is expected_revision
            stack.enter_context(patch.object(module, 'revision_for', revision))
        assert I.planner.propose_probe is ORIGINAL_PROBE
        stack.enter_context(patch.object(I.planner, 'propose_probe', probe))
        for module_name in B.BINDINGS:
            module = importlib.import_module(module_name)
            assert module.next_check is ORIGINAL_CHECK
            stack.enter_context(patch.object(module, 'next_check', check))
        yield
