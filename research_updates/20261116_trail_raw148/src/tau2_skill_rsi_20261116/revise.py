"""One explicitly new bounded revision after a failed executable contract.

The grid is now development feedback, NOT independent acceptance. The surface
cases were sealed before either proposal and were never called on proposal1.
"""
import argparse
import propose_accept as PA
from skill import *

PARENT=ROOT/'runs/tau2_skill_proposal_accept_20261116_01'
REFLECT=PA.PROMPT+'''
This is a single revision of the supplied rejected parent skill. Its natural-language explanation says stale observations must be refreshed, but its executable rules omitted that condition. Repair that program-versus-intent mismatch without broadening scope or making unobserved facts true. Treat the development diagnostic as feedback, not a source of case-specific factual evidence. No separate acceptance cases are supplied. Preserve source-bound justifications. Return the complete candidate JSON, not a patch.'''


def prepare(out):
    out=out.resolve();assert out.is_relative_to(ROOT/'runs');out.mkdir(parents=True,exist_ok=False)
    old=load(PARENT/'ACCEPTANCE.json');assert not old['accepted'] and old['physical_calls']==1 and not old['surfaces']
    packet=load(PARENT/'PROPOSAL_PACKET.json');packet['rejected_parent']=load(PARENT/'RAW_CANDIDATE.json')
    packet['development_diagnostic']='The prior candidate omitted refresh of known but stale device settings despite promising this in its explanation. Do not substitute old readings for fresh observations.'
    save(out/'PROPOSAL_PACKET.json',packet)
    for name in ('ACCEPTANCE_GRID.json','ACCEPTANCE_SURFACES.json'):(out/name).write_bytes((PARENT/name).read_bytes())
    files=[HERE_SKILL/'skill.py',HERE_SKILL/'propose_accept.py',Path(__file__)];pins={}
    for file in files:
        pins[file.name]=sha(file);dest=out/'code_snapshot'/file.name;dest.parent.mkdir(exist_ok=True);dest.write_bytes(file.read_bytes())
    protocol=load(PARENT/'PROTOCOL.json');protocol.update(code=pins,proposal_prompt=REFLECT,
        files={name:sha(out/name) for name in ('PROPOSAL_PACKET.json','ACCEPTANCE_GRID.json','ACCEPTANCE_SURFACES.json')},
        parent_skill=digest(load(PARENT/'CANDIDATE.json')),parent_run=str(PARENT),
        acceptance='648-case grid is now a development regression check. Sixteen original presealed surface/counterfactual cases remain withheld from proposal and revision; no earlier extraction request on them. Native state fixtures verify actual operation. One revision only; no new loop in this batch.',
        scope='One reflected executable skill revision from a failed development contract, followed by independently withheld synthetic acceptance. Not a benchmark or RSI-gain claim.')
    save(out/'PROTOCOL.json',protocol);save(out/'PROTOCOL_FROZEN.json',dict(sha256=digest(protocol)))
    print(json.dumps(dict(prepared=str(out),parent_rejected=True,revision_calls=1,withheld_extraction_cases=16)))


def live(out):
    # The original frozen driver is reused without changing its original file
    # or prior artifacts; this new protocol explicitly reclassifies the grid.
    PA.PROMPT=REFLECT
    PA.live(out)
    lineage=load(out/'LINEAGE.json');lineage.update(parent=digest(load(PARENT/'CANDIDATE.json')),
        parent_run=str(PARENT),development_feedback='stale observation program-versus-intent mismatch',
        acceptance_sources=['original withheld16 surfaces, never supplied to either proposer','native device state fixtures'],
        regression_source='648-state contract exposed only as development diagnostic; not independent anymore')
    save(out/'LINEAGE.json',lineage)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','live']);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    if args.phase=='prepare':prepare(args.out)
    else:live(args.out)
