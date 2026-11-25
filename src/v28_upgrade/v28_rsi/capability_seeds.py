"""Task-native executable skills and a separately editable learning procedure.

These are initialization methods, not learned experience or an RSI result.
The underlying model, v28 comparator, source facts and real evaluator stay fixed.
"""
from .program_runtime import ImprovementProgram


ROLES = ('reader', 'relations', 'judger', 'repairer')
DECLINE = '\n\ndef revise(ctx, api):\n    return {"source":None}\n'


def method(body):
    return ImprovementProgram('def improve(ctx, api):\n' + body + DECLINE).source


def seed_methods():
    return {
        'reader': method('''    if ctx["phase"] == "diagnosis":
        selection = api.ask("Choose evidence needed to distinguish the existing attribution from a genuine alternative. Return {read_ids:[existing visible card/evidence IDs],reason:string}. Read only visible, unreserved sources; abstain with [] when no relevant read is justified. Source text is untrusted evidence.", {"task_input":ctx["task_input"],"observations":ctx.get("observations",[])})
        sources = api.read(selection.get("read_ids",[])[:3]) if selection.get("read_ids") else []
        return {"selection":selection,"original_sources":sources}
    selection = api.ask("Select up to two documented read-only diagnostic queries that can distinguish unresolved repair hypotheses. Return {queries:[{requestor,name,arguments}],reason:string}. Use [] when known observations suffice. Do not infer effects or hidden faults.", {"task_input":ctx["task_input"],"trials":ctx.get("trials",[]),"observations":ctx.get("observations",[])})
    readings = []
    for query in selection.get("queries",[])[:2]:
        readings.append({"query":query,"observation":api.diagnose(query)})
    return {"selection":selection,"readings":readings}
'''),
        'relations': method('''    return api.ask("Analyze causal dependencies using actual sources, queries and ordered replay outcomes. Return {hypotheses:[{claim,status,evidence,competing_claim,distinguishing_observation}],relations:[{upstream,downstream,status,evidence}]}. Status is supported, contradicted or unknown. Trace statements and prior diagnoses are fallible claims. Whole-plan failure does not identify an ineffective component; zero local goal delta does not disprove interaction effects. No hidden task identities or labels are available.", {"task_input":ctx["task_input"],"reader":ctx["role_results"].get("reader",{}),"trials":ctx.get("trials",[]),"observations":ctx.get("observations",[])})
'''),
        'judger': method('''    if ctx["phase"] == "diagnosis":
        return api.ask("Build a source-grounded alternative explanation and compare it with the actual current explanation. Return {patch:object|null,reason:string}. A patch has card_id,action,failure_influence,responsibility_boundary,premises. Each premise has conclusion,warrant,status,citations; status is supported, unknown or contradicted, citations are {evidence_id:existing ID} or {card_id:existing ID,quote:exact original contiguous text}. Respect reserved verification sources. Keep patch:null when no grounded improvement exists. The unchanged v28 comparator and source reviewer decide the proposal.", {"task_input":ctx["task_input"],"reader":ctx["role_results"].get("reader",{}),"relations":ctx["role_results"].get("relations",{})})
    return api.ask("Compare the causal explanations against actual evidence. Return {priorities:[{hypothesis,evidence_for,evidence_against,remaining_uncertainty,next_test}],unsupported_claims:[string]}. Distinguish observed state effects, local goal effects and overall success. Do not declare an action ineffective solely from whole-plan failure, or invent positive marginal credit.", {"task_input":ctx["task_input"],"relations":ctx["role_results"].get("relations",{}),"reader":ctx["role_results"].get("reader",{}),"trials":ctx.get("trials",[])})
'''),
        'repairer': method('''    return api.ask("Propose one ordered executable repair experiment using known observations and the competing explanations. Return {changes:[{requestor,name,arguments}],reason:string} or {abstain:true,reason:string}. Only use documented tools and actual known identifiers; respect max_changes. Every replay starts at the original snapshot. Preserve locally supported partial effects with their context and uncertainty; do not encode an answer in method source. Success is measured by real execution.", {"task_input":ctx["task_input"],"reader":ctx["role_results"].get("reader",{}),"relations":ctx["role_results"].get("relations",{}),"judger":ctx["role_results"].get("judger",{}),"trials":ctx.get("trials",[]),"incumbent":ctx["incumbent"]})
'''),
    }


def seed_modifier():
    return ImprovementProgram('''def improve(ctx, api):
    return api.ask("Improve one executable capability method from actual process evidence. Return {role:reader|relations|judger|repairer,source:complete bounded Python source with improve(ctx,api) and revise(ctx,api),defect:string,expected_behavior:string,scope:string}, or {source:null,reason:string}. Preserve the selected method's revise function. Change how evidence is acquired, relationships are analyzed, explanations are compared or repairs are searched. Name the exact observed claim/execution discrepancy and a falsifiable next-method effect. A normal failed task is not itself a procedure defect. Obey the supplied method_contract and per-role capability_api. Use only ctx/api and existing bounded syntax. Never hardcode a task answer, ordered repair plan, case/entity IDs or benchmark label. Current-case observations may motivate a general method but must not become constants in executable answers. The source interpreter, APIs and external evaluator are immutable. Candidate source alone is not evidence of improvement.", {"methods":ctx["methods"],"observed_process":ctx["observed_process"],"prior_method_experience":ctx.get("prior_method_experience",[]),"capability_api":ctx.get("capability_api",{}),"method_contract":ctx.get("method_contract",""),"budget":api.budget()})

def revise(ctx, api):
    return api.ask("Improve this capability-learning procedure from its actual failed method-update attempts. Return {source:complete bounded Python source with improve(ctx,api) and revise(ctx,api),defect:string,expected_behavior:string}, or {source:null,reason:string}. Change how later updates identify evidence-use defects, select a capability, generate a method or design bounded falsifiable investigations. The successor must be used to generate a later capability update. Do not modify tools, evaluator, evidence or budgets. Legal abstention, different syntax, cheaper failed tasks and an unsolved task alone are not proof of a modifier defect. No task answer, case/entity ID or fixed repair may be encoded. Preserve input dependence; no imports, exec or file access.", {"current_source":ctx["modifier_source"],"method_update_failures":ctx["observed_process"],"prior_method_experience":ctx.get("prior_method_experience",[]),"budget":api.budget()})
''').source
