"""Factor the visible event text out of two single-read Who&When diagnosis methods."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import os
import sys


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SUPPORT=HERE/"support"
if not SUPPORT.exists():
    SUPPORT=HERE.parent/"who_external_reader_20261119"
sys.path.insert(0,str(SUPPORT))
import external as study

ROOT_OUT=Path(os.environ.get("COREX_MATCHED_WORK",ROOT/"runs/who_matched_views184_20261119_01")).resolve()
ORIGINAL=Path(os.environ.get("COREX_ORIGINAL_READER",ROOT/"runs/who_external_reader184_20261119_01")).resolve()
WIDTHS=("short","full")
STAGES=("A_atap","A_corex","B_atap","B_corex")


def views(row, public):
    from atap.core import render
    bundle=study.make_bundle(row, study.redacted_record(public))
    trajectory=bundle.trajectory
    roster=", ".join(trajectory.agents())
    header=f"The task and failure trajectory are as follows (agent roster: {roster}):\n"
    assert not trajectory.outcome.success and not trajectory.outcome.note
    prefix=[f"task: {trajectory.task}", "outcome: FAILURE", render.TRACE_BEGIN]
    short_lines, full_lines=[],[]
    visible, available, clipped=0,0,0
    for event in trajectory.events:
        assert set(event.payload)=={"content"} and event.action is None
        full=" ".join(event.payload["content"].split())
        short=render._short(event.payload["content"])
        native=render.render_event_line(event)
        assert native==f"[{event.index}] {event.kind} {event.agent} :: {short}"
        full_lines.append(f"[{event.index}] {event.kind} {event.agent} :: {full}")
        short_lines.append(native)
        available+=len(full)
        visible+=len(full) if short==full else len(short)-3
        clipped+=short!=full
    final=[render.TRACE_END]
    blocks={width:header+"\n".join(prefix+lines+final) for width,lines in (("short",short_lines),("full",full_lines))}
    assert blocks["short"]==header+render.judge_view(bundle)
    record=dict(events=len(full_lines),clipped_events=clipped,full_source_characters=available,
                short_source_characters=visible,**{width:dict(bytes=len(s.encode()),sha256=study.checksum(s.encode())) for width,s in blocks.items()})
    return blocks,record


def corex_user(block):
    template=study.engine.io.template()
    return template["before_events"].strip()+"\n\n"+block+template["after_seed"]


@contextmanager
def common_evidence(width):
    original_atap,original_corex=study.atap,study.corex

    def wrapped(row,public,send,method,original=None):
        blocks,_=views(row,public)
        def send_common(body):
            messages=list(body["messages"])
            assert messages[0]["role"]=="system" and messages[1]["role"]=="user"
            if method=="atap":
                assert messages[1]["content"]==blocks["short"]
                user=blocks[width]
            else:
                assert len(messages)==2
                user=corex_user(blocks[width])
            messages[1]={"role":"user","content":user}
            return send(dict(body,messages=messages))
        if method=="atap":
            return original_atap(row,public,send_common,original)
        return original_corex(row,public,send_common)

    def atap(row,public,send,original=None):
        return wrapped(row,public,send,"atap",original)

    def corex(row,public,send):
        return wrapped(row,public,send,"corex")

    study.atap,study.corex=atap,corex
    try:
        yield
    finally:
        study.atap,study.corex=original_atap,original_corex


def registered_sources():
    return {"bridge":study.checksum(Path(__file__).read_bytes()),
            "reader":study.checksum((SUPPORT/"external.py").read_bytes())}


def plan():
    original=study.read(ORIGINAL/"PROTOCOL.json")
    assert study.checksum((ORIGINAL/"PROTOCOL.json").read_bytes())==study.read(ORIGINAL/"PROTOCOL_FROZEN.json")["sha256"]
    assert original["code"]==registered_sources()["reader"] and original["source_files"]==study.native_sources()
    rows=study.read(study.MASK/"inputs/cohort.json")
    public=study.read(study.MASK/"inputs/public.json")
    assert study.checksum((study.MASK/"inputs/cohort.json").read_bytes())==original["cohort"]
    assert study.checksum((study.MASK/"inputs/public.json").read_bytes())==original["public"]
    original_requests=study.read(ORIGINAL/"REQUESTS.json")
    assert study.checksum(study.canonical(original_requests))==original["requests"]
    study.load_native()
    evidence,indexes={}, {w:{} for w in WIDTHS}
    for row in rows:
        case=row["case"]
        trace=public[case]
        assert trace["reference_task_answer"]==""
        blocks,registered=views(row,trace)
        evidence[case]=registered
        all_reserves=[]
        for width in WIDTHS:
            slot={}
            with common_evidence(width):
                for method in ("atap","corex"):
                    body=study.messages(method,row,trace)
                    user=body["messages"][1]["content"]
                    assert user==(blocks[width] if method=="atap" else corex_user(blocks[width]))
                    reservation=study.reserve(body)
                    slot[method]=dict(request=study.checksum(study.canonical(body)),reserve=reservation)
                    all_reserves.append(reservation)
            indexes[width][case]=slot
        assert indexes["short"][case]["atap"]==original_requests[case]["atap"]
        for width in WIDTHS:
            indexes[width][case]["shared_first_call_ceiling"]=max(all_reserves)
    evidence_pin=study.write(ROOT_OUT/"EVIDENCE_INDEX.json",evidence)
    protocols={}
    for width in WIDTHS:
        out=ROOT_OUT/width
        register=study.write(out/"REQUESTS.json",indexes[width])
        protocol=dict(original, requests=register, width=width, evidence=evidence_pin, bridge=registered_sources(),
                      primary="Official joint scores on common source evidence, for each reader and each width over two independent draws.",
                      resources="The same per-case ceiling across all four cells. Native decision instructions, output contracts and response normalization differ; common evidence block bytes are identical across readers.",
                      scope="Prospective follow-up on 184 development trajectories after observing the native ATAP/CoREx input-length difference. No target labels during generation.")
        digest=study.write(out/"PROTOCOL.json",protocol)
        study.write(out/"PROTOCOL_FROZEN.json",dict(sha256=digest))
        protocols[width]=digest
    statement=dict(protocols=protocols, evidence=evidence_pin, code=registered_sources(), draws=["A","B"],
        protocol_parent=study.checksum((ORIGINAL/"PROTOCOL.json").read_bytes()), external_commit=study.REV,
        primary="Two prespecified contrasts, CoREx minus ATAP at the native 400-character view and with clipping removed. A positive result across both lengths requires a positive difference in each of the two draws at each width and a pooled lower 95% family-bootstrap limit above zero for both contrasts. Report all four irrespective of sign.",
        secondary="Full minus clipped within each reader, difference in those two width effects, exact paired changes and 139-family clustered bootstrap (4000 draws, seed 20261119). Per-case remaining disagreement and candidate complementarity will guide research.",
        sampling="Eight new independent cells. Distinct physical decisions even if the two evidence lengths coincide on a particular case. Two primary decisions per method-width and case across repeats, plus only native ATAP format repairs. No cross-cell response reuse.",
        adaptation="Both methods see identical normalized task, roster, outcome marker, event indices, actors, kinds and content within a width. The CoREx native system and its task/output instructions remain, the dataset-specific question/reference/event wrapper is replaced by the shared block. ATAP short is exactly the original native request. The two methods retain their respective schemas and native decoders.",
        deployment="184 scheduled cases per cell; current deepseek-flash, temperature 0, thinking disabled, max output 4096, common per-case maximum first-request reservation. Endpoint receipts supply realized input and output tokens.")
    pin=study.write(ROOT_OUT/"PROTOCOL.json",statement)
    study.write(ROOT_OUT/"PROTOCOL_FROZEN.json",dict(sha256=pin))
    print("Registered",len(rows),"shared evidence pairs and eight prospective cells.",pin)


def attach(width):
    frozen=study.read(ROOT_OUT/"PROTOCOL.json")
    assert study.checksum((ROOT_OUT/"PROTOCOL.json").read_bytes())==study.read(ROOT_OUT/"PROTOCOL_FROZEN.json")["sha256"]
    assert registered_sources()==frozen["code"]
    assert study.checksum((ROOT_OUT/"EVIDENCE_INDEX.json").read_bytes())==frozen["evidence"]
    study.OUT=ROOT_OUT/width
    assert study.checksum((study.OUT/"PROTOCOL.json").read_bytes())==frozen["protocols"][width]
    study.verified()
    return frozen


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","live","replay"))
    cli.add_argument("--width",choices=WIDTHS)
    cli.add_argument("--workers",type=int,choices=range(1,17),default=6)
    args=cli.parse_args()
    if args.action=="plan":
        plan()
    else:
        if not args.width:
            cli.error("Select an evidence width")
        attach(args.width)
        with common_evidence(args.width):
            study.run(args.action,args.workers)
