"""Reopen a partial permission probe only when its observed state changed."""
import sys
import inspect
import importlib
from pathlib import Path
from contextlib import contextmanager, ExitStack
from types import FunctionType
from unittest.mock import patch

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE.parent / 'tau2_permission_completeness_v2_20261117'))
import integration as I
from permissions import update, status
sys.path.insert(0, str(CODE.parent / 'tau2_unanswered_check_20261117'))
import bounded_followup as B


def progress_receipt(history):
    states, at_question = {}, None
    question, observation = -1, -1
    for index, message in enumerate(history):
        if isinstance(message, I.N.messages.AssistantMessage) and message.content:
            if 'permissions' in I.planner.asked_routes(message.content):
                question, at_question = index, dict(states)
        elif isinstance(message, I.N.messages.UserMessage) and message.content and not message.tool_calls:
            if update(states, message.content):
                observation = index
    stalled = (at_question is not None and observation > question
               and status(states) == 'partial' and states == at_question)
    return dict(question_turn=question, observed_turn=observation, states_at_question=at_question,
                current_states=states, information_changed=at_question is not None and states != at_question,
                stalled=stalled)


def revision_for(history, goal):
    revision = I.revision_for(history, goal)
    receipt = progress_receipt(history)
    revision.permission_probe_progress = receipt
    revision.stalled_probes = ('permissions',) if receipt['stalled'] else ()
    return revision


probe_source = inspect.getsource(I.planner.propose_probe)
OLD = 'if missing and (name not in revision.asked'
assert probe_source.count(OLD) == 1
probe_source = probe_source.replace(OLD, 'if name not in getattr(revision, "stalled_probes", ()) and missing and (name not in revision.asked')
namespace = dict(vars(I.planner))
exec(compile(probe_source, str(Path(__file__)), 'exec'), namespace)
propose_probe = namespace['propose_probe']

check_source = B.SOURCE.replace(B.OLD_GUARD, B.NEW_GUARD)
OLD_CHECK = '        position, state = facts.get(name, (-1, None))'
assert check_source.count(OLD_CHECK) == 1
check_source = check_source.replace(OLD_CHECK, '''        if name in getattr(revision, "stalled_probes", ()):
            continue
''' + OLD_CHECK)
namespace = {**vars(I.checks), 'revision_for': revision_for}
exec(compile(check_source, str(Path(__file__)), 'exec'), namespace)
next_check = namespace['next_check']


@contextmanager
def active():
    with I.active(unanswered=True), ExitStack() as stack:
        for name in I.REVISION_BINDINGS:
            module = importlib.import_module(name)
            assert module.revision_for is I.revision_for
            stack.enter_context(patch.object(module, 'revision_for', revision_for))
        stack.enter_context(patch.object(I.planner, 'propose_probe', propose_probe))
        old = I.checks.next_check
        for name in B.BINDINGS:
            module = importlib.import_module(name)
            assert module.next_check is old
            stack.enter_context(patch.object(module, 'next_check', next_check))
        yield
