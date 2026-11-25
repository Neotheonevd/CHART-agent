"""Retain accumulated lessons while adding evidence-backed conditional corrections.

Version3 never rewrites an earlier lesson or correction. Corrections refer to a
same-target retained instruction and state a more specific applicability clause.
Whether that clause is justified remains an empirical/model judgment, not host
access to benchmark truth. No version1/version2 compiler or contract is modified.
"""
import ast
import copy

from .accumulating_policy import (
    AccumulatingPolicy, PolicyDeferError, TARGETS, MAX_RENDER_CHARS, MAX_POLICY_CHARS,
    ACCUMULATION_CONTRACT, finite_fields, _references, _summary, _v1_with_settings,
)
from .capability_agent import CapabilityBundle, clean_learning_input
from .capability_seeds import ROLES, seed_methods
from .core import canonical, digest
from .declarative_policy import DeclarativePolicy, _RoleCompiler, _modifier_source, _text
from .program_runtime import ImprovementProgram, ProgramError


MAX_CORRECTIONS = 128
CORRECTION_FIELDS = {'id', 'corrects', 'content', 'applicability', 'limitations', 'evidence_refs'}
V2_FIELDS = {'base', 'lessons', 'settings', 'setting_changes'}
CORRECTION_RENDER_CONTRACT = (
    'Fixed conditional-correction semantics: Every original base instruction, retained lesson '
    'and earlier correction remains recorded. A referenced instruction continues to apply in '
    'its valid scope outside the explicit conditions of a more specific correction. Each '
    'correction below is a scoped exception/countercondition, not a global replacement or '
    'permission to ignore unrelated rules. Determine applicability from the actual available '
    'evidence; the host does not supply a truth label for it.'
)
CORRECTION_UPDATE_CONTRACT = (
    '\nFixed version3 correction contract: In addition to append_guidance, updates.append_correction '
    'may add {corrects:existing same-target lesson/correction stable ID,content:string,'
    'applicability:string,limitations:string}. Cite actual outer evidence_refs and describe '
    'the observed error and falsifiable expected effect. Reference an already retained lesson '
    'or an earlier correction in the SAME target. Make an explicit conditional exception or '
    'countercondition; preserve the original instruction in the rest of its valid scope. '
    'Earlier text and all other useful rules remain retained. No global wipe, disable-all, '
    'deletion, replacement, invented/future references, task answers or source/code edits. '
    'A correction of an earlier correction follows the same conditional semantics. '
    'Applicability is a testable policy hypothesis, not a benchmark truth label.'
)


def _v2_data(data):
    return dict({'version': 2}, **{key: copy.deepcopy(data[key]) for key in V2_FIELDS})


def _correction_id(corrects, content, applicability):
    return digest({'kind': 'conditional_correction', 'corrects': corrects,
                   'content': content, 'applicability': applicability})


def _validate_correction(item, available):
    if not isinstance(item, dict) or set(item) != CORRECTION_FIELDS:
        raise ValueError('A retained correction requires exactly its immutable conditional fields')
    _text(item['corrects'], 64, 'correction.corrects', nonempty=True)
    if item['corrects'] not in available:
        raise ValueError('Correction must reference an existing earlier instruction in the same target')
    for key, maximum in (('content', 1500), ('applicability', 400), ('limitations', 400)):
        _text(item[key], maximum, 'correction.' + key, nonempty=True)
        if item[key] != item[key].strip():
            raise ValueError('Retained correction text must have normalized boundaries')
    _references(item['evidence_refs'])
    if item['id'] != _correction_id(item['corrects'], item['content'], item['applicability']):
        raise ValueError('Correction stable ID differs from its reference/content/applicability')


def _validate(data):
    if (not isinstance(data, dict) or set(data) != {'version', 'corrections'} | V2_FIELDS
            or type(data.get('version')) is not int or data['version'] != 3):
        raise ValueError('Declare a version3 retained policy and append-only corrections')
    AccumulatingPolicy.from_dict(_v2_data(data))
    if not isinstance(data['corrections'], dict) or set(data['corrections']) != set(TARGETS):
        raise ValueError('Every target requires its own ordered correction list')
    for target in TARGETS:
        items = data['corrections'][target]
        if not isinstance(items, list):
            raise ValueError('Corrections must be an ordered append-only list')
        if len(items) > MAX_CORRECTIONS:
            raise PolicyDeferError('defer:128 retained corrections per target; no history was discarded')
        available = {lesson['id'] for lesson in data['lessons'][target]}
        for item in items:
            _validate_correction(item, available)
            if item['id'] in available:
                raise ValueError('Duplicate retained correction identity')
            available.add(item['id'])
    clean_learning_input(data)
    if len(canonical(data)) > MAX_POLICY_CHARS:
        raise PolicyDeferError('defer: retained version3 policy exceeds the context representation budget; no history was discarded')


class CorrectablePolicy(AccumulatingPolicy):
    """Immutable v3: append lessons, or append finite corrections to retained rules."""

    def __init__(self, data):
        data = copy.deepcopy(data)
        if isinstance(data, dict) and data.get('version') in (1, 2):
            data = AccumulatingPolicy.from_dict(data).export()
            data['version'] = 3
            data['corrections'] = {target: [] for target in TARGETS}
        _validate(data)
        object.__setattr__(self, '_json', canonical(data))

    @classmethod
    def seed(cls, base=None):
        if base is None:
            base = AccumulatingPolicy.seed()
        return cls(base.export() if isinstance(base, DeclarativePolicy) else base)

    @classmethod
    def from_v2(cls, policy):
        data = policy.export() if isinstance(policy, DeclarativePolicy) else copy.deepcopy(policy)
        if not isinstance(data, dict) or data.get('version') != 2:
            raise ValueError('from_v2 requires an existing version2 policy')
        return cls(data)

    @classmethod
    def from_dict(cls, data):
        return cls(data)

    def effective_guidance(self, target):
        if target not in TARGETS:
            raise ValueError('Unknown corrected guidance target')
        data = self.export()
        retained = AccumulatingPolicy.from_dict(_v2_data(data)).effective_guidance(target)
        parts = [retained] if retained else []
        corrections = data['corrections'][target]
        if corrections:
            parts.append(CORRECTION_RENDER_CONTRACT)
            for ordinal, item in enumerate(corrections, 1):
                parts.append('Retained conditional correction %s [%s] of [%s]:\n%s\n'
                             'Applicability: %s\nLimitations: %s' % (
                    ordinal, item['id'], item['corrects'], item['content'],
                    item['applicability'], item['limitations']))
        text = '\n\n'.join(parts)
        if len(text) > MAX_RENDER_CHARS:
            raise PolicyDeferError('defer: complete corrected ' + target +
                ' guidance cannot fit the fixed prompt budget; retained rules/corrections were not truncated')
        return text

    def editable_schema(self):
        schema = AccumulatingPolicy.from_dict(_v2_data(self.export())).editable_schema()
        for target in TARGETS:
            schema[target]['append_correction'] = {
                'one_correction': {'corrects': 'stable ID of a same-target retained lesson or earlier correction',
                    'content': 'conditional corrective instruction, nonempty string <=1500 chars',
                    'applicability': 'specific exception/countercondition, nonempty string <=400 chars',
                    'limitations': 'retained limits of this correction, nonempty string <=400 chars',
                    'evidence_refs': 'optional nonempty subset of actual outer evidence_refs'},
                'or_list': '1..8 correction objects in dependency order',
                'semantics': 'Append a conditional exception; preserve the old instruction and unrelated useful rules. '
                    'No future/cross-target reference, deletion, global replacement or disable-all.'}
        return schema

    def compile(self):
        data = self.export()
        effective = _v1_with_settings(data['base'], data['settings'])
        for target in TARGETS:
            selected = effective['updater'] if target == 'updater' else effective['roles'][target]
            selected['guidance'] = self.effective_guidance(target)
        effective['updater']['guidance'] += ACCUMULATION_CONTRACT + CORRECTION_UPDATE_CONTRACT
        try:
            sources = {}
            for role, source in seed_methods().items():
                tree = _RoleCompiler(role, effective['roles'][role]).visit(ast.parse(source))
                sources[role] = ImprovementProgram(ast.unparse(ast.fix_missing_locations(tree))).source
            # Host-owned module provenance only: no function AST/request change
            # may receive credit solely because this declaration hash differs.
            marker = 'Host version3 declaration provenance only; policy_hash=' + self.policy_hash
            modifier = ImprovementProgram(repr(marker) + '\n' + _modifier_source(effective['updater'])).source
            return CapabilityBundle(**sources, modifier=modifier)
        except ProgramError as exc:
            raise PolicyDeferError('defer: complete corrected policy exceeds the unchanged executor: ' + str(exc)) from None

    def apply(self, raw, *, meta=False):
        allowed = {'target', 'updates', 'defect', 'evidence_refs', 'expected_effect', 'experience', 'reason'}
        if not isinstance(raw, dict) or set(raw) - allowed:
            raise ValueError('Only retained declarative update/correction data is accepted')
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
        if set(updates) - (finite_fields(target) | {'append_guidance', 'append_correction'}):
            raise ValueError('Corrections cannot replace/delete base rules or globally disable instructions')
        for field in ('defect', 'expected_effect'):
            _text(raw.get(field), 2000, field, nonempty=True)
        _references(raw.get('evidence_refs'))
        _summary(raw.get('experience'))
        data = self.export()
        existing_lesson_ids = {lesson['id'] for lesson in data['lessons'][target]}
        base = AccumulatingPolicy.from_dict(_v2_data(data))
        plain_raw = copy.deepcopy(raw)
        plain_raw['updates'].pop('append_correction', None)
        plain_child = base.apply(plain_raw, meta=meta)
        if plain_child is not None:
            for key in V2_FIELDS:
                data[key] = plain_child.export()[key]
        additions = updates.get('append_correction', [])
        if isinstance(additions, dict):
            additions = [additions]
        if not isinstance(additions, list) or len(additions) > 8:
            raise ValueError('append_correction requires one object or at most8 correction objects')
        # A newly proposed lesson in the same response is not pre-existing
        # evidence/rule context that the updater was allowed to correct.
        available = existing_lesson_ids
        available.update(item['id'] for item in data['corrections'][target])
        retained_ids = {item['id'] for item in data['corrections'][target]}
        for proposed in additions:
            if (not isinstance(proposed, dict)
                    or set(proposed) - {'corrects', 'content', 'applicability', 'limitations', 'evidence_refs'}
                    or not {'corrects', 'content', 'applicability', 'limitations'} <= set(proposed)):
                raise ValueError('A new correction requires a retained reference and explicit conditional limits')
            item = {key: proposed[key].strip() if isinstance(proposed[key], str) else proposed[key]
                    for key in ('corrects', 'content', 'applicability', 'limitations')}
            item['evidence_refs'] = copy.deepcopy(proposed.get('evidence_refs', raw['evidence_refs']))
            _references(item['evidence_refs'])
            if not set(item['evidence_refs']) <= set(raw['evidence_refs']):
                raise ValueError('Correction evidence is absent from the actual outer references')
            item['id'] = _correction_id(item['corrects'], item['content'], item['applicability'])
            _validate_correction(item, available)
            if item['id'] not in retained_ids:
                data['corrections'][target].append(item)
                retained_ids.add(item['id'])
                available.add(item['id'])
        child = type(self)(data)
        if child.policy_hash == self.policy_hash:
            return None
        child.compile()
        return child
