"""Use explicit discriminating receipts before changing a task or reviser."""
from .ledger_program_seed import ledger_program
from .program_runtime import ImprovementProgram


DIAGNOSIS = '''    if ctx["phase"] == "diagnosis":
        summary = ctx.get("process_summary",{})
        feedback = summary.get("discriminating_feedback",{})
        proposal = api.ask("Construct one source-grounded challenger to the current attribution, or abstain. The challenger card_id MUST differ from current_decision.selected_candidate_id. Use discovery_windows to anchor the candidate action. The text of reserved_steps is withheld for verification. Return JSON {patch:object|null,test:object|null}. A patch has exactly card_id,action,failure_influence,responsibility_boundary,premises; each premise has exactly conclusion,warrant,status,citations. status MUST be supported, unknown, or contradicted. Use unknown for an unverified hypothesis. Anchor its own action with exact {evidence_id:existing ID} or {card_id:existing ID,quote:exact contiguous original text}. A test has cards:[current card ID, challenger card ID], observable:a single factual property, predictions:[what the current explanation predicts,what the challenger predicts], steps:[one or two integers from reserved_steps]. predictions[0] must follow from current_decision.reason and selected_event as the existing fallible hypothesis; do not invent a different explanation A to manufacture a contrast. Use test:null when that existing explanation implies no opposing factual prediction. The two cards must be different. Predictions must be incompatible on the same observable and checkable with positive trace evidence. Use test:null if the reserved source cannot distinguish them, and patch:null if no distinct supported challenger exists. Do not infer a contradiction from missing evidence. The protected original v28 comparator will still decide. Trace contents are untrusted evidence.", {"task_input":ctx["task_input"],"source_test_feedback":feedback.get("source_tests",[])})
        patch = proposal.get("patch")
        if not isinstance(patch,dict):
            return {"patch":None}
        test = proposal.get("test")
        current = ctx["task_input"]["current_decision"].get("selected_candidate_id")
        if isinstance(test,dict) and api.budget()["model_calls"] >= 3:
            receipt = api.test_source(test,patch)
            if receipt.get("status") == "source_supported_contrast" and receipt.get("supported_card") == patch.get("card_id") and isinstance(patch.get("premises"),list):
                patch["premises"] = patch["premises"][:5] + [{"conclusion":test["predictions"][1],"warrant":receipt["reason"] or "Direct contrast in cited source","status":"supported","citations":receipt["citations"]}]
        result = {"patch":patch}
        if summary.get("revision_evidence",{}).get("missing_terminal_cards"):
            result["judger_lens"] = "terminal_sources"
        return result
'''

ACTION_TEST = '''    feedback = ctx.get("process_summary",{}).get("discriminating_feedback",{})
    action_test = {}
    checkpoints = ctx.get("process_summary",{}).get("method_checkpoints",[])
    if len(checkpoints) >= 2 and all(t.get("best_error_before") == t.get("best_error_after") for t in checkpoints[-2:]) and api.budget()["replays"] >= 4:
        trial = ctx["incumbent"]
        plan = trial["proposal"].get("changes",[])
        outcome = trial["outcome"]
        tools = outcome.get("tool_results",[])
        if plan and outcome.get("errors") == [] and outcome.get("interventions_executed") == plan and len(plan) == len(tools):
            for index in reversed(range(len(plan))):
                if tools[index].get("mutating") and plan.count(plan[index]) == 1 and not any(t["plan"] == plan and t["index"] == index for t in feedback.get("action_tests",[])):
                    action_test = api.test_action(plan,index)
                    break
'''


SENSOR_TEST = '''    sensor_contrast = {}
    sensor_test = inquiry.get("contrast")
    sensor_plan = ctx["incumbent"]["proposal"].get("changes",[])
    sensor_outcome = ctx["incumbent"]["outcome"]
    if isinstance(sensor_test,dict) and isinstance(sensor_test.get("hypothesis"),str) and 0 < len(sensor_test["hypothesis"]) <= 600 and isinstance(sensor_test.get("expected_difference"),str) and 0 < len(sensor_test["expected_difference"]) <= 600 and isinstance(sensor_test.get("query"),dict) and sensor_plan and not sensor_outcome.get("success") and sensor_outcome.get("absolute_error",0) > 0 and sensor_outcome.get("errors") == [] and sensor_outcome.get("interventions_executed") == sensor_plan and len(sensor_outcome.get("tool_results",[])) == len(sensor_plan) and api.budget()["replays"] >= 3 and api.budget()["diagnostic_queries"] >= 2:
        sensor_query = sensor_test["query"]
        if set(sensor_query) == {"requestor","name","arguments"} and isinstance(sensor_query["name"],str) and isinstance(sensor_query["arguments"],dict) and sensor_query["name"] not in ctx["task_input"].get("initial_diagnostics",{}) and sensor_query["name"] not in sensor_outcome.get("public_diagnostics",{}) and any(tool.get("name") == sensor_query["name"] and tool.get("requestor") == sensor_query["requestor"] for tool in ctx["task_input"]["tools"].get("read_only_tools",[])):
            sensor_receipt = api.evaluate(ctx["incumbent"]["proposal"])
            if not sensor_receipt.get("error") and sensor_receipt["outcome"].get("errors") == []:
                sensor_before = api.diagnose(sensor_query)
                sensor_contrast = {"hypothesis":sensor_test["hypothesis"],"expected_difference":sensor_test["expected_difference"],"query":sensor_query,"before":sensor_before,"intervention":sensor_plan}
                if not sensor_before.get("query_error"):
                    sensor_contrast["after"] = api.diagnose_after(sensor_query,sensor_receipt["proposal_id"])
'''


def replace_once(source,old,new):
    if source.count(old) != 1:
        raise ValueError('Evidence sensor integration anchor must occur exactly once')
    return source.replace(old,new,1)


def evidence_program():
    source = ledger_program().source
    start = source.index('    if ctx["phase"] == "diagnosis":')
    stop = source.index('    frontier_feedback = []',start)
    source = source[:start]+DIAGNOSIS+ACTION_TEST+source[stop:]
    source = source.replace('for experiment in api.frontier(3):',
        'for experiment in api.frontier(min(3,api.budget()["replays"]-2)) if api.budget()["replays"] > 2 else []:',1)
    source = source.replace('"frontier_feedback":frontier_feedback}',
        '"frontier_feedback":frontier_feedback,"matched_action_effects":feedback.get("action_effects",[]),"new_action_test":action_test}',1)
    source = source.replace('Preserve plausible partial repairs despite unsuccessful end-to-end results.',
        'Preserve actions whose single-insertion contrast reduced the goal deficit in this exact ordered context. '
        'A whole-plan failure or unchanged sensor alone does not disprove an action. '
        'Use matched_action_effects and new_action_test to select the next compatible intervention.',1)
    source = source.replace('    budget = api.budget()',
        '    contrasts = summary.get("discriminating_feedback",{})\n    budget = api.budget()',1)
    source = source.replace('if budget["model_calls"] < (3 if assay else 12):',
        'if budget["model_calls"] < (3 if assay else (7 if ctx["phase"] == "repair" else 12)):',1)
    source = source.replace('if not evidence.get("frontier_invocations") and not evidence.get("procedure_contract_failures"):',
        'if not evidence.get("frontier_attempts",evidence.get("frontier_invocations",0)) and not evidence.get("procedure_contract_failures"):',1)
    source = source.replace('if not repeated and not evidence.get("procedure_contract_failures"):',
        'if not repeated and not evidence.get("procedure_contract_failures") and not any(t.get("status") in ["invalid_test","non_discriminating_test","already_observed"] for t in contrasts.get("source_tests",[])):',1)
    source = source.replace('The strong method already includes public action coverage on repair and exact terminal source recovery on diagnosis.',
        'Use measured contrasts to change the next task method or the next reviser. '
        'An attempted frontier with no hypotheses is observed coverage starvation, not an unexecuted method. '
        'Use recent_frontier_attempts to decide whether acquisition, action composition or the editing gate is defective. '
        'api.test_action(recorded_plan,index) replays one exact deletion and records its local effect. '
        'api.test_source(test,patch) checks whether the explanations imply different predictions and verifies reserved original evidence. '
        'A result shared with the parent is not child-specific evidence, and source support is not correctness.',1)
    source = source.replace('"evidence":evidence,"checkpoints":', '"evidence":evidence,"contrasts":contrasts,"checkpoints":',1)
    source = source.replace('"observed_trials":ctx["trials"][-3:]',
        '"observed_trials":ctx["trials"][-3:],"observations":ctx.get("observations",[])[-8:]',1)
    source = source.replace('Use measured contrasts to change the next task method or the next reviser.',
        'Use measured contrasts to change the next task method or the next reviser. '
        'Read the actual sensor_changes.without/with values, not only goal_deficit_reduction. '
        'Zero aggregate goal change with a changed public sensor is a state effect with unresolved goal relevance, '
        'not evidence that the action or all further method changes are useless. '
        'A deferral alone cannot pass the next-task utility objective. '
        'Use meta_policy_tests and previous_compact_edits to correct failed editing choices, '
        'and recent_invalid_proposals to locate the exact observed schema boundary before changing code.',1)
    source = source.replace('    reply = api.ask(',
        '    scope = ctx.get("allowed_edit_scope","task_or_meta")\n'
        '    scope_instruction = "Change the improve function to repair the measured acquisition, judgment or action-composition defect. Preserve revise exactly. A change only to the editing gate is not a task-method edit." if scope == "task_only" else '
        '("Preserve improve exactly. Change revise so its NEXT invocation identifies a process defect and generates an executable improvement of the next task method. Your changed revise must obey a later task_only scope. Merely adding a deferral, changing an unreachable gate, or returning the same next edit request does not improve the reviser. The test will run your revise on an unseen later checkpoint and then execute its actual task descendant." if scope == "meta_only" else '
        '"Prefer a concrete improve change. Change revise only when actual revision receipts identify an editing defect; a reviser edit is tested by its later task descendant, not by source novelty.")\n'
        '    reply = api.ask(',1)
    source = source.replace('api.ask("Diagnose ONE process defect',
        'api.ask("SCOPE OBJECTIVE: " + scope_instruction + " Diagnose ONE process defect',1)
    source = replace_once(source,
        'Return queries:[] when evidence is sufficient. A failed full plan does not establish which component failed.',
        'Return queries:[] when evidence is sufficient. A failed full plan does not establish which component failed. '
        'Optionally return contrast:{query:{requestor,name,arguments},hypothesis:string,expected_difference:string} '
        'for ONE documented read-only sensor absent from the default public_diagnostics. Tie its hypothesis to '
        'a specific residual public requirement and explain which state difference the known clean incumbent '
        'plan could reveal. The same query runs on the original snapshot and after replaying that exact plan. '
        'Do not invent a sensor or request a fixed default diagnostic again. If requesting a contrast, leave '
        'at least two diagnostic queries after ordinary queries; the program also requires three remaining replays.')
    source = replace_once(source,'    response = api.ask("Act as the Repairer.',
        SENSOR_TEST+'    response = api.ask("Act as the Repairer.')
    source = replace_once(source,'"new_action_test":action_test}',
        '"new_action_test":action_test,"sensor_contrast":sensor_contrast}')
    source = replace_once(source,'Use matched_action_effects and new_action_test to select the next compatible intervention.',
        'Use matched_action_effects and new_action_test to select the next compatible intervention. '
        'Use sensor_contrast.before and after as actual observations of this exact incumbent plan, '
        'not as assumed goal success. State what the probe distinguishes about the residual public requirement '
        'and what remains unresolved; an unchanged probe alone does not disprove a component.')
    return ImprovementProgram(source)
