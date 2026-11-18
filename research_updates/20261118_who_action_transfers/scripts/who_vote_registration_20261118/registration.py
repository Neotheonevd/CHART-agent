"""Apply the frozen blind acquisition policy and reinterpret only admitted response bytes."""
from contextlib import ExitStack,closing
import json
from pathlib import Path
import sqlite3
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'who_blind_challenge_20261118'))
import blind_trial as parent
from selective_worktree_rules import who_contrastive_registration as rule

c,a,s=parent.c,parent.a,parent.s
ROUTES=('original20','learned20','available82','supplement82')


def interpret(db,row,public,value):
    vote=value['vote'];native=value['incumbent']
    if not vote:
        assert value['decision']==native
        return {m:native for m in rule.MODES},None
    fee=vote['fee'];stage=fee['stage']
    req=a.io.Request.build(stage,a.io.public_messages(public,row['group'],stage))
    cell=db.execute("SELECT key,checksum,raw,status FROM slots WHERE case_key=? AND stage=?",(row['case'],stage)).fetchone()
    if not cell or cell[3]!='complete' or req.key!=cell[0] or fee['response']!=cell[1]:
        raise a.io.UnresolvedExchange('Requested independent diagnosis was never admitted')
    raw=cell[2]
    assert c.parse_answer(public,row,stage,raw,req)==vote
    text=json.loads(raw)['choices'][0]['message']['content']
    return rule.review(public,a.b.registry(public),text,a.io.parse_plain(text,row['filename']),native,value['pairs'],vote,value['decision'])


def execute(route,rows,publics,exchange_by_case,folder,caps,binding):
    values,schedule=c.execute(route,rows,publics,exchange_by_case,folder,caps,binding)
    out={}
    with ExitStack() as stack:
        books={phase:stack.enter_context(closing(sqlite3.connect((folder/(phase+'.sqlite')).as_uri()+'?mode=ro',uri=True))) for phase in schedule}
        for row in rows:
            cid=row['case'];value=values[cid]
            actions,result=interpret(books[row['phase']],row,publics[cid],value)
            assert actions['blind_parent']==value['decision']
            out[cid]=dict(actions=actions,adjudication=result,fees=value['charges'],blind=value['vote'],incumbent=value['incumbent'])
    return out,schedule
