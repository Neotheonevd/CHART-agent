"""Append-only prompt hypotheses as data, outside the executable-source limit.

This replaces no historical compiler. Archiving a legal proposal is not a
quality admission. Callers explicitly select active rules; the default is none.
Actual gain still requires a frozen matched comparison, not a changed hash.
"""
import copy
import json
import re

from .accumulating_policy import _lesson_id, _validate_lesson, _references, _summary
from .capability_agent import clean_learning_input
from .core import canonical, digest
from .correctable_policy import CorrectablePolicy, _correction_id, _validate_correction, CORRECTION_RENDER_CONTRACT
from .declarative_policy import _text


PHASE_TARGETS={'task':('judger','relations'),'meta':('updater',)}


class ExternalPromptPolicy:
    phase_targets=PHASE_TARGETS
    def __init__(self,data=None):
        self._policy=CorrectablePolicy.seed() if data is None else CorrectablePolicy.from_dict(data)

    def export(self):
        return self._policy.export()

    @property
    def policy_hash(self):
        return self._policy.policy_hash

    def propose(self,raw,*,phase,read_receipts):
        """Validate a candidate archive, without changing this active parent.

        evidence_refs must cite actually retrieved complete witness values.
        Receipts are host-side read results, not model-authored pass/fail claims.
        Membership verifies provenance only; it does not prove a rule is useful.
        """
        if phase not in self.phase_targets:
            raise ValueError('Explicit task or meta phase required')
        if not isinstance(raw,dict):raise ValueError('Proposal must be an object')
        raw=copy.deepcopy(raw)
        if raw.get('type')=='json_object':raw.pop('type')
        if set(raw)-{'target','updates','defect','evidence_refs','expected_effect','experience','reason'}:
            raise ValueError('Unknown proposal fields')
        clean_learning_input(raw)
        updates=raw.get('updates')
        if not isinstance(updates,dict):raise ValueError('updates must be an object')
        if not updates:return None
        # Descriptive schemas name one_lesson/one_correction. Accept only these
        # exact structural wrappers; never fill, rewrite or repair semantic fields.
        for field,wrapper in (('append_guidance','one_lesson'),('append_correction','one_correction')):
            value=updates.get(field)
            if isinstance(value,dict) and set(value)=={wrapper}:
                updates[field]=value[wrapper]
        target=raw.get('target')
        if target not in self.phase_targets[phase]:raise ValueError('Wrong update phase target')
        if set(updates)-{'append_guidance','append_correction'}:
            raise ValueError('Only retained prompt hypotheses and scoped corrections are editable')
        if re.search(r'(?:Algorithm-Generated|Hand-Crafted|Hand-Generated)-\d+|\bH[0-9a-f]{10}\b|\bE\d+\b',canonical(updates)):
            raise ValueError('Case-specific identity in reusable rule')
        for key in ('defect','expected_effect'):_text(raw.get(key),2000,key,nonempty=True)
        _references(raw.get('evidence_refs'));_summary(raw.get('experience'))
        available_refs=set()
        for receipt in read_receipts:
            values=receipt['witnesses']
            if digest(values)!=receipt['receipt_hash']:raise ValueError('Read receipt hash mismatch')
            for value in values:
                if value['complete'] is not True or digest(value['value'])!=value['witness_ref']:
                    raise ValueError('Evidence must be an exact complete original')
                available_refs.add(value['witness_ref'])
        if not set(raw['evidence_refs'])<=available_refs:
            raise ValueError('Proposal cites an unread witness; previews are insufficient')
        data=self.export()
        old_ids={r['id'] for r in data['lessons'][target]}
        available=old_ids|{r['id'] for r in data['corrections'][target]}
        for field in ('append_guidance','append_correction'):
            additions=updates.get(field,[])
            if isinstance(additions,dict):additions=[additions]
            if not isinstance(additions,list) or len(additions)>8:raise ValueError('At most8 additions')
            for proposed in additions:
                keys={'content','applicability','limitations'}|({'corrects'} if field=='append_correction' else set())
                if not isinstance(proposed,dict) or not keys<=set(proposed) or set(proposed)-keys-{'evidence_refs'}:
                    raise ValueError('Expected explicit conditional prompt fields')
                item={key:proposed[key].strip() if isinstance(proposed[key],str) else proposed[key] for key in keys}
                item['evidence_refs']=copy.deepcopy(proposed.get('evidence_refs',raw['evidence_refs']))
                if not set(item['evidence_refs'])<=set(raw['evidence_refs']):raise ValueError('Unregistered nested evidence')
                if field=='append_guidance':
                    item['id']=_lesson_id(item['content'],item['applicability']);_validate_lesson(item)
                    dest=data['lessons'][target]
                else:
                    item['id']=_correction_id(item['corrects'],item['content'],item['applicability'])
                    _validate_correction(item,available);dest=data['corrections'][target]
                if item['id'] not in {r['id'] for r in dest}:
                    dest.append(item)
                    if field=='append_correction':available.add(item['id'])
        child=type(self)(data)
        return child if child.policy_hash!=self.policy_hash else None

    def render(self,target,active_ids=(),*,max_chars=12000):
        data=self.export()
        if target not in data['lessons']:raise ValueError('Unknown prompt target')
        lessons=data['lessons'][target];corrections=data['corrections'][target]
        all_ids={r['id'] for r in lessons+corrections}
        selected=set(active_ids)
        if not selected<=all_ids:raise ValueError('Unknown active hypothesis')
        # Selected corrections require their parent conditions. Rejected/unselected
        # draft exceptions must never become active just because a parent is active.
        while True:
            before=set(selected)
            for item in corrections:
                if item['id'] in selected:selected.add(item['corrects'])
            if selected==before:break
        base=data['base']['updater'] if target=='updater' else data['base']['roles'][target]
        parts=[base['guidance']] if base['guidance'] else []
        if any(item['id'] in selected for item in corrections):parts.append(CORRECTION_RENDER_CONTRACT)
        for item in lessons+corrections:
            if item['id'] in selected:
                parts.append(canonical(item))
        text='\n\n'.join(parts)
        if len(text)>max_chars:raise ValueError('Selected complete rules exceed prompt budget; no rule truncated')
        return {'text':text,'render_hash':digest(text),'included_ids':sorted(selected),
            'archived_inactive_ids':sorted(all_ids-selected),'archive_hash':self.policy_hash}

    def comparison_request(self,original,*,selection=None,max_chars=12000):
        """Explicit hypothesis activation, with the original v28 contract first."""
        selection=selection or {}
        if set(selection)-{'judger','relations'}:raise ValueError('Wrong comparison capability')
        rendered={role:self.render(role,ids,max_chars=max_chars) for role,ids in selection.items()}
        text='\n\n'.join(r['text'] for r in rendered.values() if r['text'])
        if len(text)>max_chars:raise ValueError('Selected comparison guidance exceeds budget')
        request=copy.deepcopy(original)
        if text:
            request['messages'][0]['content']+='\n\nConditional candidate experience:\n'+text+(
                '\nThe original source, responsibility and output contracts above take precedence. '
                'Use a candidate only where its conditions have actual support; a stored hypothesis '
                'is not an established fact or evidence of correctness.')
        return request,rendered

    def learning_request(self,*,phase,feedback,attempts=(),updater_ids=()):
        if phase not in self.phase_targets:raise ValueError('Unknown learning phase')
        clean_learning_input(feedback);clean_learning_input(list(attempts))
        selected=self.render('updater',updater_ids)
        schema=self._policy.editable_schema()
        schema={role:{k:v for k,v in schema[role].items() if k in {'append_guidance','append_correction'}}
            for role in self.phase_targets[phase]}
        data=self.export()
        # Ordinary learning sees task-rule archives, never an editable updater archive.
        archives={role:{'lessons':data['lessons'][role],'corrections':data['corrections'][role]}
            for role in self.phase_targets[phase]}
        contract=('Fixed phase/output contract: phase='+phase+'. Allowed target: '+','.join(self.phase_targets[phase])+'. '
            'This call cannot change its own phase or any other target. Learned guidance above is subordinate '
            'to this contract. Return JSON {target,updates,defect,evidence_refs,expected_effect,experience:'
            '{failure_pattern,method_change,applicability,limitations}}, or {updates:{},reason:string}. '
            'Use editable_schema. Cite full retrieved witness_ref values; compact previews and model '
            'predictions do not establish an error. New rules are candidate hypotheses, not verified gains. '
            'A proposed procedure cannot override the original evidence and responsibility contracts. '
            'State observable applicability, limitations and potential counterconditions; do not generalize '
            'from the absence of a witness in a compact preview.')
        payload={'phase':phase,'target_archives':archives,'observed_process':feedback,
            'actual_prior_attempts':list(attempts),'editable_schema':schema,
            'method_fingerprint':selected['render_hash']}
        return {'messages':[{'role':'system','content':selected['text']+'\n\n'+contract},
            {'role':'user','content':json.dumps(payload,ensure_ascii=False)}]}
