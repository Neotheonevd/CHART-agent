"""Admit only completed earlier traces; re-register every transferred decision against the current trace."""
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
import sqlite3
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import deploy_who_terminal_rejection as deploy
from selective_worktree_rules import who_task_family_memory as policy

old=deploy.study
a,s=old.a,old.s
ARMS=('reference82','reference83','frozen_same','chronological_same','source_only','top_source',
      'keep_question_terms','wrong_source_step','matched_other','frozen_analogy','frozen_analogy_top',
      'recipient_alone','recipient_within_actor')


@dataclass
class Prior:
    case: str
    group: str
    phase: str
    position: int
    trace: object
    decision: dict
    cues: list


def previous(store,target,group,phase):
    # A similar but different question is a harder control than a uniformly random donor.
    eligible=[v for v in store if v.group!=group]
    twin=next((v for v in eligible if v.trace.family==target.family),None)
    frozen=twin if twin and twin.phase=='calibration' and phase=='evaluation' else None
    def neighbor(values):
        best=None
        for v in values:
            shared=len(v.trace.question & target.question)
            if not shared:
                continue
            score=(shared/len(v.trace.question | target.question),-abs(len(v.trace.units)-len(target.units)),-v.position)
            if best is None or score>best[0]:
                best=score,v
        return best[1] if best else None
    others=[v for v in eligible if v.trace.family!=target.family]
    return twin,frozen,neighbor(others),neighbor([v for v in others if phase=='evaluation' and v.phase=='calibration'])


def register(case,public,seed,trace,choice,state):
    if not seed:
        return None
    candidate=trace.coord(choice.current.step)
    ref=trace.cite(choice.current)
    if not state:
        bound,history,_,_=a.e.native.bootstrap(case,public,seed)
        state.extend((bound,history))
    result,status,receipt=a.b.nom.commit(*state,candidate,dict(start=ref['start'],end=ref['end'],kind='trace_operation'),
        'The nominated operation is physically present in the current trace at the cited span.')
    if status!='committed':
        return None
    assert result==candidate and receipt['sha256']==ref['sha256']
    return result


def one(row,public,trace,seed,base82,base83,store):
    local=policy.local(trace,seed)
    local_actor=policy.local(trace,seed,True)
    twin,frozen,other,analog=previous(store,trace,row['group'],row['phase'])
    state=[]
    marks={}
    decisions={'reference82':dict(decision=base82),'reference83':dict(decision=base83)}
    def table(name,donor,cues=None,mask=True):
        pairs=policy.align(trace,donor.trace,donor.cues if cues is None else cues,mask) if donor else []
        marks[name]=dict(donor=donor.case if donor else None,donor_position=donor.position if donor else None,
                         choices=policy.public_choices(trace,donor.trace if donor else None,pairs))
        return pairs
    def choose(name,pairs,passed):
        candidate=register(row['case'],public,seed,trace,pairs[0],state) if passed else None
        decisions[name]=dict(decision=candidate or base83,registered=candidate is not None)
    past=table('same',twin)
    choose('frozen_same',past,bool(frozen) and policy.accept(past,local,'strict'))
    choose('chronological_same',past,policy.accept(past,local,'strict'))
    choose('source_only',past,policy.accept(past,local,'source_only'))
    choose('top_source',past,policy.accept(past,local,'top'))
    unmasked=table('unmasked',twin,mask=False)
    choose('keep_question_terms',unmasked,policy.accept(unmasked,local,'strict'))
    wrong_cues=[]
    if twin and twin.decision:
        wrong_step=next((i for i in twin.trace.units if i!=twin.decision['step']),None)
        wrong_cues=twin.trace.units.get(wrong_step,[])
    wrong=table('wrong_step',twin,wrong_cues)
    choose('wrong_source_step',wrong,policy.accept(wrong,local,'strict'))
    # Restrict the placebo's possible interventions to the identical chronological twin opportunities.
    other_rows=table('matched_other',other if twin else None)
    choose('matched_other',other_rows,policy.accept(other_rows,local,'strict'))
    analogy=table('frozen_analogy',analog)
    choose('frozen_analogy',analogy,policy.accept(analogy,local,'strict'))
    choose('frozen_analogy_top',analogy,policy.accept(analogy,local,'top'))
    for name,rows in [('recipient_alone',local),('recipient_within_actor',local_actor)]:
        marks[name]=dict(choices=policy.public_choices(trace,None,rows))
        choose(name,rows,policy.distinctive(rows))
    assert set(decisions)==set(ARMS)
    return decisions,marks


def execute(rows,publics,exchange,folder,caps,binding):
    corrected,schedule=deploy.execute(rows,publics,exchange,folder,caps,binding)
    def forbid(*args):
        raise AssertionError('Existing native cohort requested additional transport')
    native,restored=a.execute('online',rows,publics,lambda _:forbid,folder,caps,work_identity=binding)
    assert schedule==restored
    table={}
    store=[]
    with ExitStack() as stack:
        books={phase:stack.enter_context(closing(sqlite3.connect((folder/(phase+'.sqlite')).resolve().as_uri()+'?mode=ro',uri=True)))
               for phase in schedule}
        ordered=[row for phase in ('calibration','evaluation') for row in rows if row['phase']==phase]
        for i,row in enumerate(ordered):
            case=row['case'];public=publics[case]
            a.e.native.reject_gold(public)
            base=native[case]['decision'];latest=corrected[case]['decision'];fees=native[case]['charges']
            assert corrected[case]['charges']==fees
            seed=old.entry.admitted_seed(books[row['phase']],row,public,fees[0])
            trace=policy.Trace(public,a.b.registry(public))
            arms,marks=one(row,public,trace,seed,base,latest,store)
            assert all(p['donor_position']<i for p in marks.values() if p.get('donor') is not None)
            table[case]=dict(case=case,group=row['group'],phase=row['phase'],order=i,family=trace.family,charges=fees,arms=arms,proposals=marks)
            store.append(Prior(case,row['group'],row['phase'],i,trace,latest,policy.source_windows(trace,latest,seed)))
    return [table[r['case']] for r in rows]
