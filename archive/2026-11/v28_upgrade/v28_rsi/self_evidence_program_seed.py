"""Archive-aware evidence acquisition and explicit v28 process self-diagnosis.

This is a separate profile. Its fixed controls share the same task method;
neither an archived partial state nor a source edit establishes an RSI gain.
"""
from .evidence_program_seed import ACTION_TEST, SENSOR_TEST, evidence_program
from .program_runtime import ImprovementProgram


ARCHIVE_ACTION_TEST = '''    feedback = ctx.get("process_summary",{}).get("discriminating_feedback",{})
    action_test = {}
    checkpoints = ctx.get("process_summary",{}).get("method_checkpoints",[])
    if len(checkpoints) >= 2 and all(t.get("best_error_before") == t.get("best_error_after") for t in checkpoints[-2:]) and api.budget()["replays"] >= 4:
        for trial in [ctx["incumbent"]] + list(reversed(ctx["trials"])):
            if not isinstance(trial,dict) or trial.get("error"):
                continue
            plan = (trial.get("proposal") or {}).get("changes",[])
            outcome = trial.get("outcome",{})
            tools = outcome.get("tool_results",[])
            if plan and outcome.get("errors") == [] and outcome.get("interventions_executed") == plan and len(plan) == len(tools):
                for index in reversed(range(len(plan))):
                    if tools[index].get("mutating") and plan.count(plan[index]) == 1 and not any(t["plan"] == plan and t["index"] == index for t in feedback.get("action_tests",[])):
                        action_test = api.test_action(plan,index)
                        break
            if action_test:
                break
'''


ARCHIVE_SENSOR_SELECTION = '''    sensor_contrast = {}
    sensor_test = inquiry.get("contrast")
    sensor_trial = ctx["incumbent"]
    sensor_requested = sensor_test.get("proposal_id") if isinstance(sensor_test,dict) else None
    sensor_initial_plan = sensor_trial["proposal"].get("changes",[])
    sensor_initial_outcome = sensor_trial["outcome"]
    if sensor_requested is not None or not sensor_initial_plan or sensor_initial_outcome.get("errors") != [] or sensor_initial_outcome.get("interventions_executed") != sensor_initial_plan or len(sensor_initial_outcome.get("tool_results",[])) != len(sensor_initial_plan):
        sensor_trial = {}
        for trial in [ctx["incumbent"]] + list(reversed(ctx["trials"])):
            if not isinstance(trial,dict) or trial.get("error"):
                continue
            plan = (trial.get("proposal") or {}).get("changes",[])
            outcome = trial.get("outcome",{})
            if plan and outcome.get("errors") == [] and outcome.get("interventions_executed") == plan and len(plan) == len(outcome.get("tool_results",[])) and (sensor_requested is None or isinstance(sensor_requested,str) and trial.get("proposal_id") == sensor_requested):
                sensor_trial = trial
                break
    sensor_plan = (sensor_trial.get("proposal") or {}).get("changes",[])
    sensor_outcome = sensor_trial.get("outcome",{})
'''


SELF_DIAGNOSIS = '''    own = dict(ctx)
    own["phase"] = "self"
    own["trajectory"] = summary.get("self_process_events",ctx["trajectory"])
    diagnosis = improve(own,api)
'''


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('Self-evidence integration anchor must occur exactly once: '+old[:80])
    return source.replace(old, new, 1)


def self_evidence_program():
    source = evidence_program().source
    source = replace_once(source, ACTION_TEST, ARCHIVE_ACTION_TEST)
    selection = '''    sensor_contrast = {}
    sensor_test = inquiry.get("contrast")
    sensor_plan = ctx["incumbent"]["proposal"].get("changes",[])
    sensor_outcome = ctx["incumbent"]["outcome"]
'''
    archive_sensor = replace_once(SENSOR_TEST, selection, ARCHIVE_SENSOR_SELECTION)
    archive_sensor = replace_once(archive_sensor,
        'sensor_receipt = api.evaluate(ctx["incumbent"]["proposal"])',
        'sensor_receipt = api.evaluate(sensor_trial["proposal"])')
    source = replace_once(source, SENSOR_TEST, archive_sensor)
    source = replace_once(source,
        'for experiment in api.frontier(min(3,api.budget()["replays"]-2)) if api.budget()["replays"] > 2 else []:',
        'for experiment in api.frontier(min(3,api.budget()["replays"]-3)) if api.budget()["replays"] > 3 else []:')
    source = replace_once(source,
        '{"task_input":ctx["task_input"],"trials":ctx["trials"],"observations":observations,"process_summary":ctx.get("process_summary",{})}',
        '{"task_input":ctx["task_input"],"trials":ctx["trials"],"incumbent":ctx["incumbent"],"observations":observations,"process_summary":ctx.get("process_summary",{})}')
    source = replace_once(source,
        'contrast:{query:{requestor,name,arguments},hypothesis:string,expected_difference:string}',
        'contrast:{proposal_id:optional existing clean trial ID,query:{requestor,name,arguments},hypothesis:string,expected_difference:string}')
    source = replace_once(source,
        'a specific residual public requirement and explain which state difference the known clean incumbent plan could reveal.',
        'a specific residual public requirement and explain which state difference an actually observed clean nonempty trial could reveal. '
        'Use proposal_id to select an existing clean trial; an unknown ID will not be tested. '
        'Without an ID use a clean incumbent, or the most recent clean nonempty trial if the incumbent cannot provide a complete clean plan. '
        'Selecting an archived plan for evidence does not promote it to the protected output or establish goal success.')
    source = replace_once(source,
        'if budget["model_calls"] < (3 if assay else (7 if ctx["phase"] == "repair" else 12)):',
        'if budget["model_calls"] < (4 if assay else (8 if ctx["phase"] == "repair" else 12)):')
    source = replace_once(source,
        '    scope = ctx.get("allowed_edit_scope","task_or_meta")',
        SELF_DIAGNOSIS+'    scope = ctx.get("allowed_edit_scope","task_or_meta")')
    source = replace_once(source,
        '"current_source":ctx["source"],"phase":ctx["phase"],"evidence":evidence',
        '"current_source":ctx["source"],"phase":ctx["phase"],"self_diagnosis":diagnosis,"evidence":evidence')
    source = replace_once(source,
        'Diagnose ONE process defect from actual receipts, then make one small executable edit.',
        'Use the fallible v28 self_diagnosis to locate ONE process defect in actual receipts, '
        'then make one small executable edit. A diagnosis is a hypothesis to check, not a new observed fact.')
    return ImprovementProgram(source)
