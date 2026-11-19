"""Observe real decision boundaries without changing a request, response, budget or decision."""
from contextlib import ExitStack, contextmanager
from functools import wraps
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch


def coordinate(value):
    if not value or not isinstance(value.get("agent"),str) or type(value.get("step")) is not int:
        return None
    return {k:value[k] for k in ("agent","step")}


def cite(public, sources, handle, quote):
    if not isinstance(handle,str) or handle not in sources or not isinstance(quote,str) or not quote.strip():
        return None
    source = sources[handle]
    i = source["step"]
    event = public["history"][i]["content"]
    inside = source["text"].find(quote)
    offset = event.find(source["text"])
    if min(inside,offset) < 0:
        return None
    start = offset + inside
    if event[start:start+len(quote)] != quote:
        raise ValueError("Source quote lost its original coordinates")
    return dict(step=i,start=start,end=start+len(quote),text=quote,
                sha256=sha256(quote.encode("utf-8")).hexdigest())


@contextmanager
def observe(a, records):
    current = []
    original_run, original_ask = a.run_case, a.EfficientCase.ask
    original_owned, original_observed = a.e.owned_choice, a.b.entry.decide
    original_delivery, original_binding = a.b.parent.decide, a.e.retained.decide

    @wraps(original_run)
    def run_case(row, public, *args, **kwargs):
        state = dict(public=public,review=None,stages={},citations={},mechanisms={})
        current.append(state)
        try:
            value = original_run(row,public,*args,**kwargs)
            state["charges"] = value["charges"]
            if state["stages"]["binding"] != value["decision"]:
                raise ValueError("Final observed boundary differs from the original output")
            records[row["case"]] = {k:v for k,v in state.items() if k != "public"}
            return value
        finally:
            current.pop()

    @wraps(original_ask)
    def ask(solver, folder, prompt, payload):
        value = original_ask(solver,folder,prompt,payload)
        if folder.name == "after":
            state = current[-1]
            receipt = payload.get("reader_receipt") or {}
            sources = payload["source_windows"]
            pair = payload["candidate_steps"]
            proposal = {}
            for role in ("incumbent","alternative","use"):
                handle = value.get(role+"_span")
                appropriate = {k:v for k,v in sources.items() if v["step"] == pair[role]} if role in pair else sources
                handle = a.e.native.flow.bound_span(value,role,sources,set(appropriate)) if appropriate else None
                proposal[role] = cite(state["public"],sources,handle,value.get(role+"_quote"))
            producer = cite(state["public"],sources,receipt.get("producer"),receipt.get("producer_quote"))
            consumer = cite(state["public"],sources,receipt.get("consumer"),receipt.get("consumer_quote"))
            state["review"] = dict(head=solver.selected,pair=pair,status=value.get("incumbent_status"),
                selected=value.get("selected"),reader_relation=receipt.get("relation"),
                reader_direction=receipt.get("direction"),handoff=receipt.get("handoff",{}).get("status"),
                producer=producer,consumer=consumer,judgment=proposal)
        return value

    @wraps(original_owned)
    def owned(case, public, seed, decision):
        value = original_owned(case,public,seed,decision)
        current[-1]["stages"].update(seed=coordinate(seed),native=decision,owned=value)
        return value

    @wraps(original_observed)
    def observed(case, public, seed, base, proof, arms):
        result = original_observed(case,public,seed,base,proof,arms)
        answer = result["full"]
        state = current[-1]
        state["stages"]["observed"] = answer["decision"]
        state["citations"]["observed"] = answer["citation"]
        state["mechanisms"]["observed"] = answer.get("nomination")
        return result

    @wraps(original_delivery)
    def delivery(case, public, seed, before, arms):
        result = original_delivery(case,public,seed,before,arms)
        answer = result["phase_aware"]
        state = current[-1]
        state["stages"]["delivery"] = answer["decision"]
        state["citations"]["delivery"] = answer["citation"]
        state["mechanisms"]["delivery"] = answer.get("copy_proof")
        return result

    @wraps(original_binding)
    def binding(row, public, seed, base, charges, fee, source, arm):
        value, extras, route = original_binding(row,public,seed,base,charges,fee,source,arm)
        state = current[-1]
        state["stages"]["binding"] = value["decision"]
        state["citations"]["binding"] = value["citation"]
        state["mechanisms"]["binding"] = route
        return value,extras,route

    with ExitStack() as patches:
        for module, name, replacement in ((a,"run_case",run_case),(a.EfficientCase,"ask",ask),
                (a.e,"owned_choice",owned),(a.b.entry,"decide",observed),(a.b.parent,"decide",delivery),
                (a.e.retained,"decide",binding)):
            patches.enter_context(patch.object(module,name,replacement))
        yield
