"""Exercise decisive-value, active-use, separate-cause, and echo decisions on controlled evidence."""
from copy import deepcopy


def fixtures(binding):
    cats=["Formatting Errors","Tool Selection Errors"]
    tax={"categories":cats}
    words=["dispatched item AB24", "submit(item AB24)", "rejected both AB24 and Q71"]
    atoms={i:{"span":"span"+str(i),"node":i,"start":0,"end":len(w),"text":w} for i,w in enumerate(words)}
    fields={i:[[0,len(w),role]] for i,(w,role) in enumerate(zip(words,("model_output","tool_arguments","final_return")))}
    tests={"source":[0],"target":[1],"both_observations_usable":True,"relation_id":0}
    def raw():
        return dict(relation_id=0,verdict="upstream_origin",source_at=0,target_at=1,outcome_at=2,
                    source_category=cats[0],target_category=cats[1],proof=dict(use="tool_argument",
                    left=dict(quote=words[0],value="AB24"),right=dict(quote=words[1],value="AB24",cue="submit"),effect_quote=words[2]))
    observed={}
    def check(name,row,fs,expected,mode="bound"):
        public=binding.parse({"relation_verdicts":[row]},tax,atoms)["relation_verdicts"][0]
        result=binding.check_relation(public,tests,atoms,fs,[2],mode)
        assert result==expected,(name,result,expected)
        observed[name]=result
    check("adoption_at_received_argument",raw(),fields,"supported")
    history=deepcopy(fields);history[1][0][2]="received_history"
    check("same_value_in_history",raw(),history,"wrong_recorded_field")
    check("drop_field_control",raw(),history,"supported","no_fields")
    p=raw();p["verdict"]="downstream_change"
    check("unaltered_value",p,fields,"value_test_failed")
    check("drop_value_control",p,fields,"supported","no_values")
    original=atoms[0]["text"]
    atoms[0]["text"]=original.replace("AB24","CD17")
    p["proof"]["left"]={"quote":atoms[0]["text"],"value":"CD17"}
    check("changed_value",p,fields,"supported")
    atoms[0]["text"]=original
    p=raw();p["proof"]["right"]["quote"]="unrecorded quote"
    check("unrecorded_quote",p,fields,"missing_observed_action_or_quotes")
    p=raw();p["proof"]["right"]["cue"]="AB24"
    check("payload_alone",p,fields,"missing_specific_value_or_cue")
    p=raw();p["verdict"]="independent";p["proof"]["use"]="local_violation"
    check("one_payload_two_charges",p,fields,"same_local_observation")
    atoms[0]["text"]=original.replace("AB24","CD17")
    p["proof"]["left"]={"quote":atoms[0]["text"],"value":"CD17"}
    check("two_local_observations",p,fields,"supported")
    p["verdict"]="joint_block"
    check("joint_separate_outcome",p,fields,"supported")
    p["proof"]["effect_quote"]=None
    check("joint_missing_effect",p,fields,"no_separate_recorded_outcome")
    atoms[0]["text"]=original
    echo=dict(draft_id=0,at=1,witness=0,kind="history_echo",left=dict(quote=words[1],value="AB24"),right=dict(quote=words[0],value="AB24"))
    review=binding.parse({"draft_reviews":[echo]},tax,atoms)["draft_reviews"][0]
    desc={"draft":[[1,0]]};ev=[dict(span_id=x["span"]) for x in atoms.values()]
    current={("span0",cats[0]),("span1",cats[0])}
    args=(review,desc,[(0,len(words[1]))],ev,cats,atoms)
    assert binding.echo_review(*args,history,current,"bound")==("span1",cats[0])
    assert binding.echo_review(*args,fields,current,"bound") is None
    assert binding.echo_review(*args,history,{("span1",cats[0])},"bound") is None
    assert binding.occurrence("AB24 AB24","AB24",1,8) is None
    observed["echo_with_active_alternative"]="supported"
    observed["genuine_local_action"]="kept"
    observed["echo_without_retained_source"]="kept"
    observed["ambiguous_quote"]="declined"
    return observed
