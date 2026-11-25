"""Append-only procedural lessons over fixed role and updater instructions.

Version2 preserves the complete version1 base, ordered lessons and finite-setting
history. It never silently replaces, drops or truncates earlier prompt lessons.
This is an executable representation, not evidence of empirical RSI benefit.
"""
import ast
import copy

from .capability_agent import CapabilityBundle, clean_learning_input
from .capability_seeds import ROLES, seed_methods
from .core import canonical, digest
from .declarative_policy import (
    DeclarativePolicy, ROLE_FIELDS, UPDATER_FIELDS, SUMMARY_FIELDS,
    _RoleCompiler, _modifier_source, _text, editable_schema as v1_schema,
)
from .program_runtime import ImprovementProgram, ProgramError


TARGETS = (*ROLES, 'updater')
MAX_LESSONS = 128
MAX_SETTING_CHANGES = 512
# The unchanged interpreter limits individual string literals to16000 chars.
# Leave space for its fixed task/update contracts and recipe instructions.
MAX_RENDER_CHARS = 12000
MAX_POLICY_CHARS = 256000
LESSON_FIELDS = {'id', 'content', 'applicability', 'limitations', 'evidence_refs'}
CHANGE_FIELDS = {'id', 'ordinal', 'target', 'before', 'after', 'evidence_refs',
                 'defect', 'expected_effect', 'experience'}
ACCUMULATION_CONTRACT = (
    '\nFixed accumulation contract: Existing base instructions and earlier lessons are retained. '
    'To add a procedural lesson use updates.append_guidance:{content:string,applicability:string,'
    'limitations:string}. State when the lesson applies and where it may fail; cite the actual '
    'events.record_hash values in the outer evidence_refs. Do not return guidance, replace or '
    'delete an earlier rule, return source/code, or hide a task answer in a lesson. '
    'Repeated content under the same applicability is a no-op. Finite recipe/limit/focus '
    'changes are separately logged setting changes, not accumulated prompt lessons. '
    'If existing rules conflict, propose an additional explicitly scoped clarification; '
    'this interface does not silently remove either rule. Decline when no supported addition exists.'
)


class PolicyDeferError(ValueError):
    """A retained-history/resource boundary; not a claimed capability defect."""
    deferred = True


def finite_fields(target):
    return (UPDATER_FIELDS if target == 'updater' else ROLE_FIELDS[target]) - {'guidance'}


def _settings(base):
    return {target: {key: copy.deepcopy((base['updater'] if target == 'updater'
        else base['roles'][target])[key]) for key in finite_fields(target)} for target in TARGETS}


def _v1_with_settings(base, settings):
    value = copy.deepcopy(base)
    for target in TARGETS:
        selected = value['updater'] if target == 'updater' else value['roles'][target]
        selected.update(copy.deepcopy(settings[target]))
    # Validate all finite values while guidance is still the bounded original base.
    return DeclarativePolicy.from_dict(value).export()


def _references(refs):
    if not isinstance(refs, list) or not 1 <= len(refs) <= 12:
        raise ValueError('A supported addition requires bounded evidence references')
    for ref in refs:
        _text(ref, 256, 'evidence_refs', nonempty=True)
    if len(set(refs)) != len(refs):
        raise ValueError('Duplicate evidence references')


def _summary(value):
    if not isinstance(value, dict) or set(value) != SUMMARY_FIELDS:
        raise ValueError('Bounded abstract experience summary required')
    for key, text in value.items():
        _text(text, 800, key)


def _lesson_id(content, applicability):
    return digest({'content': content, 'applicability': applicability})


def _validate_lesson(lesson):
    if not isinstance(lesson, dict) or set(lesson) != LESSON_FIELDS:
        raise ValueError('Unknown or missing retained lesson fields')
    for key, maximum in (('content', 1500), ('applicability', 400), ('limitations', 400)):
        _text(lesson[key], maximum, 'lesson.' + key, nonempty=True)
        if lesson[key] != lesson[key].strip():
            raise ValueError('Retained lesson text must be normalized at its boundaries')
    _references(lesson['evidence_refs'])
    if lesson['id'] != _lesson_id(lesson['content'], lesson['applicability']):
        raise ValueError('Retained lesson stable ID differs from its content/applicability')


def _validate(data):
    if not isinstance(data, dict) or set(data) != {'version', 'base', 'lessons', 'settings', 'setting_changes'}:
        raise ValueError('Declare version2 base, lessons, settings and setting_changes')
    if type(data['version']) is not int or data['version'] != 2:
        raise ValueError('Unsupported accumulating policy version')
    base = DeclarativePolicy.from_dict(data['base']).export()
    if (not isinstance(data['lessons'], dict) or set(data['lessons']) != set(TARGETS)
            or not isinstance(data['settings'], dict) or set(data['settings']) != set(TARGETS)):
        raise ValueError('Every registered target requires lessons and finite settings')
    for target in TARGETS:
        if not isinstance(data['lessons'][target], list):
            raise ValueError('Retained lessons must be an ordered list')
        if len(data['lessons'][target]) > MAX_LESSONS:
            raise PolicyDeferError('defer:128 retained lessons per target; no history was truncated')
        seen = set()
        for lesson in data['lessons'][target]:
            _validate_lesson(lesson)
            if lesson['id'] in seen:
                raise ValueError('Duplicate retained lesson identity')
            seen.add(lesson['id'])
        if not isinstance(data['settings'][target], dict) or set(data['settings'][target]) != finite_fields(target):
            raise ValueError('Unknown finite settings for ' + target)
    changes = data['setting_changes']
    if not isinstance(changes, list):
        raise ValueError('Finite setting history must be an ordered list')
    if len(changes) > MAX_SETTING_CHANGES:
        raise PolicyDeferError('defer: finite-setting history is full; no history was truncated')
    replayed = _settings(base)
    for ordinal, change in enumerate(changes, 1):
        if not isinstance(change, dict) or set(change) != CHANGE_FIELDS:
            raise ValueError('Unknown or missing setting history fields')
        target = change['target']
        if target not in TARGETS or type(change['ordinal']) is not int or change['ordinal'] != ordinal:
            raise ValueError('Invalid setting history target or ordinal')
        before, after = change['before'], change['after']
        if (not isinstance(before, dict) or not isinstance(after, dict) or not before
                or set(before) != set(after) or set(before) - finite_fields(target)):
            raise ValueError('Invalid finite setting history edit')
        if any(replayed[target][key] != value for key, value in before.items()):
            raise ValueError('Finite setting history does not continue its preceding state')
        if any(before[key] == after[key] for key in before):
            raise ValueError('Unchanged fields do not create setting history')
        _references(change['evidence_refs'])
        _summary(change['experience'])
        _text(change['defect'], 2000, 'defect', nonempty=True)
        _text(change['expected_effect'], 2000, 'expected_effect', nonempty=True)
        if change['id'] != digest({key: value for key, value in change.items() if key != 'id'}):
            raise ValueError('Finite setting history identity mismatch')
        replayed[target].update(copy.deepcopy(after))
        _v1_with_settings(base, replayed)
    if replayed != data['settings']:
        raise ValueError('Finite settings differ from retained change history')
    _v1_with_settings(base, data['settings'])
    clean_learning_input(data)
    if len(canonical(data)) > MAX_POLICY_CHARS:
        raise PolicyDeferError('defer: retained policy context exceeds the explicit representation budget; no history was truncated')


class AccumulatingPolicy(DeclarativePolicy):
    """Immutable append-only v2 data, compatible with declarative episodes."""

    def __init__(self, data):
        data = copy.deepcopy(data)
        if isinstance(data, dict) and data.get('version') == 1:
            base = DeclarativePolicy.from_dict(data).export()
            data = {'version': 2, 'base': base, 'lessons': {target: [] for target in TARGETS},
                    'settings': _settings(base), 'setting_changes': []}
        _validate(data)
        object.__setattr__(self, '_json', canonical(data))

    @classmethod
    def seed(cls, base=None):
        if base is None:
            base = DeclarativePolicy.seed()
        return cls(base.export() if isinstance(base, DeclarativePolicy) else base)

    @classmethod
    def from_v1(cls, policy):
        data = policy.export() if isinstance(policy, DeclarativePolicy) else copy.deepcopy(policy)
        if not isinstance(data, dict) or data.get('version') != 1:
            raise ValueError('from_v1 requires an existing version1 policy')
        return cls(data)

    @classmethod
    def from_dict(cls, data):
        return cls(data)

    def effective_guidance(self, target):
        """Render every retained lesson, in order, without changing the base."""
        if target not in TARGETS:
            raise ValueError('Unknown accumulated guidance target')
        data = self.export()
        base = data['base']['updater'] if target == 'updater' else data['base']['roles'][target]
        parts = ['Retained base guidance:\n' + base['guidance']] if base['guidance'] else []
        for ordinal, lesson in enumerate(data['lessons'][target], 1):
            parts.append('Retained lesson %s [%s]:\n%s\nApplicability: %s\nLimitations: %s' % (
                ordinal, lesson['id'][:12], lesson['content'], lesson['applicability'], lesson['limitations']))
        text = '\n\n'.join(parts)
        if len(text) > MAX_RENDER_CHARS:
            raise PolicyDeferError('defer: accumulated ' + target +
                ' guidance exceeds the fixed executor prompt budget; all earlier lessons remain retained')
        return text

    def editable_schema(self):
        schema = v1_schema()
        lesson = {'content': 'new reusable instruction, nonempty string <=1500 chars',
            'applicability': 'explicit applicability, nonempty string <=400 chars',
            'limitations': 'explicit limits/counterconditions, nonempty string <=400 chars',
            'evidence_refs': 'optional nonempty subset of the actual outer evidence_refs'}
        for target in TARGETS:
            schema[target].pop('guidance', None)
            schema[target]['append_guidance'] = {'one_lesson': copy.deepcopy(lesson),
                'or_list': '1..8 lesson objects', 'semantics': 'Append only; preserve base and every earlier lesson. '
                    'Same content plus same applicability is a no-op. No deletion or replacement.'}
        return schema

    def compile(self):
        data = self.export()
        effective = _v1_with_settings(data['base'], data['settings'])
        for target in TARGETS:
            selected = effective['updater'] if target == 'updater' else effective['roles'][target]
            selected['guidance'] = self.effective_guidance(target)
        effective['updater']['guidance'] += ACCUMULATION_CONTRACT
        try:
            sources = {}
            for role, source in seed_methods().items():
                tree = _RoleCompiler(role, effective['roles'][role]).visit(ast.parse(source))
                sources[role] = ImprovementProgram(ast.unparse(ast.fix_missing_locations(tree))).source
            # Provenance only: finite settings can return to an earlier value while
            # the full retained history differs. The existing store addresses its
            # declaration objects by compiled bundle hash, so bind that history
            # with an inert module docstring. It changes no function AST, request
            # or executable instruction and must never receive method/RSI credit.
            provenance = 'Host declaration provenance only; policy_hash=' + self.policy_hash
            modifier = ImprovementProgram(repr(provenance) + '\n' +
                                          _modifier_source(effective['updater'])).source
            return CapabilityBundle(**sources, modifier=modifier)
        except ProgramError as exc:
            raise PolicyDeferError('defer: retained accumulated guidance cannot fit the unchanged executor: ' + str(exc)) from None

    def apply(self, raw, *, meta=False):
        allowed = {'target', 'updates', 'defect', 'evidence_refs', 'expected_effect', 'experience', 'reason'}
        if not isinstance(raw, dict) or set(raw) - allowed:
            raise ValueError('Only append-only declarative update data is accepted')
        clean_learning_input(raw)
        updates = raw.get('updates')
        if not isinstance(updates, dict):
            raise ValueError('updates must be a JSON object')
        if not updates:
            if 'reason' in raw:
                _text(raw['reason'], 1000, 'reason')
            return None
        target = raw.get('target')
        if target not in ({'updater'} if meta else set(ROLES)):
            raise ValueError('Wrong editable target for this update function')
        if set(updates) - (finite_fields(target) | {'append_guidance'}):
            raise ValueError('Base guidance and retained lessons cannot be replaced or deleted')
        for key in ('defect', 'expected_effect'):
            _text(raw.get(key), 2000, key, nonempty=True)
        _references(raw.get('evidence_refs'))
        _summary(raw.get('experience'))
        data = self.export()
        before_hash = self.policy_hash
        additions = updates.get('append_guidance', [])
        if isinstance(additions, dict):
            additions = [additions]
        if not isinstance(additions, list) or len(additions) > 8:
            raise ValueError('append_guidance requires one lesson object or at most8 lesson objects')
        retained_ids = {lesson['id'] for lesson in data['lessons'][target]}
        for proposed in additions:
            if (not isinstance(proposed, dict) or set(proposed) - {'content', 'applicability', 'limitations', 'evidence_refs'}
                    or not {'content', 'applicability', 'limitations'} <= set(proposed)):
                raise ValueError('New lessons require content, applicability and limitations; no replacement operations')
            lesson = {key: proposed[key].strip() if isinstance(proposed[key], str) else proposed[key]
                      for key in ('content', 'applicability', 'limitations')}
            lesson['evidence_refs'] = copy.deepcopy(proposed.get('evidence_refs', raw['evidence_refs']))
            _references(lesson['evidence_refs'])
            if not set(lesson['evidence_refs']) <= set(raw['evidence_refs']):
                raise ValueError('A lesson cites evidence absent from its actual update')
            lesson['id'] = _lesson_id(lesson['content'], lesson['applicability'])
            _validate_lesson(lesson)
            if lesson['id'] not in retained_ids:
                data['lessons'][target].append(lesson)
                retained_ids.add(lesson['id'])
        current = data['settings'][target]
        proposed_settings = copy.deepcopy(data['settings'])
        proposed_settings[target].update({key: copy.deepcopy(value) for key, value in updates.items()
                                          if key != 'append_guidance'})
        # Validate even equal-looking values: True must not be accepted as limit1.
        _v1_with_settings(data['base'], proposed_settings)
        changed = {key: copy.deepcopy(value) for key, value in updates.items()
                   if key != 'append_guidance' and current[key] != value}
        if changed:
            change = {'ordinal': len(data['setting_changes']) + 1, 'target': target,
                'before': {key: copy.deepcopy(current[key]) for key in changed}, 'after': changed,
                'evidence_refs': copy.deepcopy(raw['evidence_refs']), 'defect': raw['defect'],
                'expected_effect': raw['expected_effect'], 'experience': copy.deepcopy(raw['experience'])}
            change['id'] = digest(change)
            data['setting_changes'].append(change)
            current.update(changed)
        child = type(self)(data)
        if child.policy_hash == before_hash:
            return None
        # Refuse an unusable next policy explicitly; do not silently discard old rules.
        child.compile()
        return child
