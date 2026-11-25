"""Shared localized-edit initialization. This manual interface fix is not RSI gain."""
from .program_runtime import ImprovementProgram


APPLY = '''    edits = reply.get("edits",[])
    if not isinstance(edits,list) or not edits or len(edits) > 3 or not isinstance(source,str):
        reply["source"] = None
        return reply
    for edit in edits:
        old = edit.get("old")
        new = edit.get("new")
        if not isinstance(old,str) or not old or not isinstance(new,str) or old == new or source.count(old) != 1:
            reply["source"] = None
            reply["edit_error"] = "Ambiguous, unchanged or invalid localized edit"
            return reply
        source = source.replace(old,new,1)
    reply["source"] = source
    return reply
'''


def delta_capability_modifier():
    source = '''def improve(ctx, api):
    reply = api.ask("Identify one concrete role-method defect supported by the actual process events, then implement a localized change to that method. Return JSON {role:reader|relations|judger|repairer,edits:[{old:exact unique nonempty substring of that current method,new:replacement Python text}],defect:string,expected_behavior:string,scope:string}. At most3 edits. Return edits:[] if no supported defect. Do not return the old complete source or merely describe the intended change. Every old string must occur exactly once and new must differ. Preserve the role's revise function. Follow method_contract and capability_api. Improve evidence selection, causal relation analysis, explanation comparison or repair search rather than confidence wording. A failed task or zero local goal delta alone is not a process error. The task observations and old diagnoses can be wrong; separate facts from claims. No case IDs, cached entity values, fixed repair sequences, tool outputs, hidden assertions or benchmark answers in source. New methods must acquire case-specific information at runtime.", {"methods":ctx["methods"],"observed_process":ctx["observed_process"],"prior_method_experience":ctx.get("prior_method_experience",[]),"method_contract":ctx.get("method_contract",""),"capability_api":ctx.get("capability_api",{}),"budget":api.budget()})
    source = ctx["methods"].get(reply.get("role"))
''' + APPLY + '''
def revise(ctx, api):
    reply = api.ask("Improve this learning procedure using its actual method-update failures. Return JSON {edits:[{old:exact unique nonempty substring of current_source,new:replacement Python text}],defect:string,expected_behavior:string}, at most3 edits, or edits:[] if no real update is justified. The edited improve procedure will generate a later role-method update; its actual descendant will be tested. Change how evidence-use defects are identified, role targets selected, methods generated or investigations designed. A legal decline, unsolved task, textual change or cheaper failure does not establish a learner defect. Keep the bounded context/API contract and both functions executable. Do not encode the current task answer or alter evaluator, sources, tools or budgets.", {"current_source":ctx["modifier_source"],"actual_method_update_failures":ctx["observed_process"],"prior_method_experience":ctx.get("prior_method_experience",[]),"budget":api.budget()})
    source = ctx["modifier_source"]
''' + APPLY
    return ImprovementProgram(source).source
