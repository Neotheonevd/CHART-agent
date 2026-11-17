"""One bounded user-assisted action for an unresolved required permission.

This is an unvalidated development candidate. Unlisted is still unknown, never
silently reclassified as denied or granted. Existing eligible checks retain
priority; explicit transfer, refusal, unsupported action and prior attempts defer.
"""
import sys
import re
import importlib
from pathlib import Path
from contextlib import contextmanager, ExitStack
from unittest.mock import patch

OWN = Path(__file__).resolve().parent
sys.path.insert(0, str(OWN.parent / 'tau2_permission_progress_20261117'))
import progress as P

ORDER = ('sms', 'storage')


def action_question(name):
    assert name in ORDER
    return (f'Please try granting the {name.upper() if name == "sms" else name} permission to your default messaging app '
            f'using grant_app_permission with app_name="messaging" and permission="{name}", if this option is available. '
            'Tell me whether this one permission was granted or could not be enabled. Do not change other settings yet.')


def attempted_or_unavailable(history, name):
    for message in history:
        text = (message.content or '').lower().replace('’', "'")
        if message.role == 'assistant' and re.search(r'\b' + name + r'\b', text):
            if ('permission' in text and re.search(r'\b(?:grant|allow|enable)\b', text)):
                return True
        if message.role == 'user' and not message.tool_calls:
            if 'permission' in text and re.search(r"\b(?:do not want|don't want|refuse|won't)\b", text):
                return True
            if re.search(r'\b' + name + r'\b', text) and (
                re.search(r"\b(?:cannot|can't|unable to)\s+(?:grant|enable|allow)\b", text)
                or re.search(r'\b(?:unsupported|not available|no such option)\b', text)):
                return True
    return False


def next_check(history, learned_routes=None):
    original = P.next_check(history, learned_routes)
    if original is not None:
        return original
    if P.I.checks.requested_goal(history) != 'mms':
        return None
    if any(message.role == 'user' and P.I.checks.EXPLICIT_TRANSFER.search(message.content or '')
           for message in history):
        return None
    revision = P.revision_for(history, 'mms')
    if revision.outcome != 'failed' or revision.facts.get('permissions', (-1, None))[1] != 'partial':
        return None
    receipt = revision.permission_probe_progress
    if not receipt['stalled']:
        return None
    states = receipt['current_states']
    for name in ORDER:
        if states.get(name) == 'granted' or attempted_or_unavailable(history, name):
            continue
        return dict(check='permission_action', question=action_question(name),
                    source_turn=receipt['observed_turn'], failed_retest=revision.retest,
                    fixed_check='permission_action', permission=name, observation=states.get(name, 'unknown'),
                    learning_target=dict(kind='resolve_unconfirmed_prerequisite', prerequisites=['permissions'],
                                         source_turn=receipt['observed_turn']),
                    evidence='Same partial public permission report after a repeated check. No new inferred clear/denied fact.',
                    action_kind='bounded_user_assisted_permission_grant_not_read_only')
    return None


@contextmanager
def active():
    with P.active(), ExitStack() as stack:
        for name in P.B.BINDINGS:
            module = importlib.import_module(name)
            assert module.next_check is P.next_check
            stack.enter_context(patch.object(module, 'next_check', next_check))
        yield
