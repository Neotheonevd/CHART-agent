"""Bounded Judger method choices; source validation and scoring stay fixed."""
import copy


LENSES={
    'v28':'Use the original v28 comparison unchanged.',
    'terminal_sources':'Expose bounded terminal text from the same recorded original events where the selected card omitted it. Apply the original comparison and exact citation rules.',
    'control_dependency':'Treat a recorded directive as an action only when its content actually constrained downstream search or execution. Check the directive, evidence it was inherited, and the feasible alternative it excluded. Earlier timing or general planning alone does not transfer responsibility.',
    'observation_provenance':'Test whether the claimed observation was authored by the responsible agent or actually returned by a tool, and whether a later action inherited it. Require a positive trace-backed discrepancy and downstream use; missing text alone does not prove fabrication.',
    'counterfactual_dependency':'Compare the strongest source-supported error candidates by the minimal feasible correction at each point. Trace which later decisions depended on that action and check for independent blockers or successful recovery. State uncertainty: this is a trace-based counterfactual hypothesis, not an executed replay.',
    'window_binding':'After comparing the candidates, bind selected_event.quote to a short, exact contiguous substring of the selected candidate card\'s source_windows[].content. Check the selected card ID and source_step before returning. Evidence excerpts, source observations, and earlier proposed quotes may support the rationale but are ineligible as the selected quote unless the exact substring also occurs inside that selected card window. Copy a window passage that identifies the visible action without inventing support. Report any limit in the visible action or uncertainty fields.',
    'recovery_coverage':'Separate a defect that remained active at the terminal failure from an earlier setback that the trace shows was corrected. Check whether the supposed correction changed the state or only asserted recovery; do not assume an unobserved repair.'
}


def comparison_with_lens(request,lens):
    if not isinstance(lens,str) or lens not in LENSES:raise ValueError('Unknown bounded Judger lens')
    if lens in {'v28','terminal_sources'}:return request
    adapted=copy.deepcopy(request)
    adapted['messages'][0]['content']+='\n\nCOReX METHOD VARIANT: use this additional causal comparison procedure. The original evidence, citation, event and JSON requirements still apply. In your answer describe observable causal warrants without mentioning method or variant names.\n'+LENSES[lens]
    return adapted
