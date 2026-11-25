"""Accumulated data policy bound to the original strong ledger task executor.

The task code, its search/coverage loops and its original prompts are fixed.
Only retained natural-language lessons/corrections are layered into those prompts.
"""
import copy

from .accumulating_policy import AccumulatingPolicy
from .capability_agent import CapabilityBundle
from .capability_seeds import ROLES
from .core import canonical
from .declarative_policy import DeclarativePolicy
from .ledger_prompt_overlay import TEMPLATE_ID, ledger_overlay_for_policy


def load_inner(value):
    if value.get('version') == 3:
        from .correctable_policy import CorrectablePolicy
        return CorrectablePolicy.from_dict(value)
    if value.get('version') == 2:
        return AccumulatingPolicy.from_dict(value)
    raise ValueError('Strong task policy requires a retained-history declaration')


class StrongLedgerPolicy(DeclarativePolicy):
    """Version4 binds declaration and executor identity for immutable checkout."""
    def __init__(self, data):
        data = copy.deepcopy(data)
        if (not isinstance(data, dict) or set(data) != {'version', 'executor', 'policy'}
                or type(data['version']) is not int or data['version'] != 4
                or data['executor'] != TEMPLATE_ID):
            raise ValueError('Declare the fixed strong-ledger executor and version4 policy')
        inner = load_inner(data['policy'])
        # These settings describe a different task template. Do not silently
        # claim that old four-role limits/recipes control the fixed ledger code.
        expected = AccumulatingPolicy.seed().export()['settings']
        for role in ROLES:
            if inner.export()['settings'][role] != expected[role]:
                raise ValueError('Strong task execution accepts accumulated guidance, not unused role settings')
        object.__setattr__(self, '_json', canonical(data))

    @classmethod
    def seed(cls, base=None):
        if base is None:
            from .correctable_policy import CorrectablePolicy
            base = CorrectablePolicy.seed()
        if isinstance(base, cls):
            return cls.from_dict(base.export())
        value = base.export() if isinstance(base, DeclarativePolicy) else copy.deepcopy(base)
        return cls({'version': 4, 'executor': TEMPLATE_ID, 'policy': value})

    @classmethod
    def from_dict(cls, data):
        return cls(data)

    def inner(self):
        return load_inner(self.export()['policy'])

    def effective_guidance(self, target):
        return self.inner().effective_guidance(target)

    def editable_schema(self):
        schema = self.inner().editable_schema()
        for role in ROLES:
            schema[role] = {key: value for key, value in schema[role].items()
                            if key in {'append_guidance', 'append_correction'}}
        return schema

    def apply(self, raw, *, meta=False):
        updates = raw.get('updates') if isinstance(raw, dict) else None
        if isinstance(updates, dict) and updates:
            allowed = {'append_guidance', 'append_correction'} | ({'focus'} if meta else set())
            if set(updates) - allowed:
                raise ValueError('Only actual strong-task prompt lessons/corrections are editable')
        child = self.inner().apply(raw, meta=meta)
        if child is None:
            return None
        candidate = type(self).seed(child)
        candidate.compile()
        return candidate

    def compile(self):
        inner = self.inner()
        sources = inner.compile().sources()
        task = ledger_overlay_for_policy(inner)
        # A single strong task invocation owns the original Reader+Judger or
        # Reader+Repairer phases. Mark only its actually executed outer role.
        sources.update(judger=task.source, repairer=task.source)
        return CapabilityBundle(**sources)
