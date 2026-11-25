"""Persistent token admission and native Argus drain; no research scheduler."""
import datetime
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess


class TokenLimitReached(RuntimeError):
    pass


def snapshot(base):
    base=Path(base)
    result={}
    for path in sorted((base/'studies').glob('argus_reader_handoff_*/research_ledger/ledger.sqlite3')):
        with closing(sqlite3.connect(f'file:{path.as_posix()}?mode=ro',uri=True,timeout=15)) as db:
            total=db.execute('SELECT COALESCE(SUM(COALESCE(tokens,reserved)),0) FROM calls').fetchone()[0]
        result[path.relative_to(base).as_posix()]=int(total)
    for path in sorted((base/'studies').glob('argus_reader_handoff_*/experiments/GLOBAL_LEDGER.json')):
        data=json.loads(path.read_text('utf-8'))
        result[path.relative_to(base).as_posix()]=int(data['known_tokens'])+int(data['reserved_or_inflight_tokens'])
    return result


class TokenBudget:
    def __init__(self,base,run):
        self.base=Path(base).resolve()
        self.run=Path(run).resolve()
        self.path=self.base/'ARGUS_TOKEN_POLICY.json'
        config=json.loads(self.path.read_text('utf-8')) if self.path.exists() else {}
        self.wrap_file=self.base/config.get('wrap_marker','ARGUS_TOKEN_WRAPUP.json')
        self.drain_marker=self.base/config.get('drain_marker','ARGUS_TOKEN_DRAIN_REQUESTED.json')

    def policy(self):
        p=json.loads(self.path.read_text('utf-8'))
        assert p['enabled']
        if p.get('mode')=='timebox':
            assert datetime.datetime.fromisoformat(p['deadline_utc'])>datetime.datetime.fromisoformat(p['soft_deadline_utc'])
        else:
            assert 0<p['soft_limit_tokens']<p['hard_limit_tokens']
        return p

    def used(self):
        baseline=self.policy()['baseline']
        now=snapshot(self.base)
        if set(baseline)-set(now):
            raise TokenLimitReached('A baseline ledger is missing; cannot safely admit spending')
        return sum(max(0,total-int(baseline.get(key,0))) for key,total in now.items())

    def status(self):
        p=self.policy();used=self.used()
        if p.get('mode')=='timebox':
            return {'incremental_tokens_known_plus_reserved':used,'mode':'timebox','hard_limit_tokens':None,'remaining_tokens':None,'deadline_utc':p['deadline_utc'],'paid_requests_paused':bool(p.get('paid_requests_paused',False)),'run':str(self.run),'at':datetime.datetime.now(datetime.timezone.utc).isoformat()}
        return {'incremental_tokens_known_plus_reserved':used,
                'soft_limit_tokens':p['soft_limit_tokens'],'hard_limit_tokens':p['hard_limit_tokens'],
                'remaining_tokens':max(0,p['hard_limit_tokens']-used),
                'paid_requests_paused':bool(p.get('paid_requests_paused',False)),
                'run':str(self.run),'at':datetime.datetime.now(datetime.timezone.utc).isoformat()}

    def note_wrapup(self,reason):
        data=dict(self.status(),reason=reason,kind='host budget receipt, not a model research conclusion')
        # Exact predictions/reports and existing checkpoints remain untouched.
        (self.run/'TOKEN_BUDGET_STOP.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
        if not self.wrap_file.exists():
            self.wrap_file.write_text(json.dumps(data,indent=2),encoding='utf-8')

    def prepare(self,request,reservation):
        p=self.policy();used=self.used()
        if p.get('paid_requests_paused'):
            raise TokenLimitReached('User paused paid API requests; offline diagnostics only')
        body=dict(request)
        if p.get('mode')=='timebox':
            now=datetime.datetime.now(datetime.timezone.utc)
            if now>=datetime.datetime.fromisoformat(p['deadline_utc']):
                self.note_wrapup('4-hour deadline reached; no new API requests')
                raise TokenLimitReached('4-hour deadline reached; request not sent')
            if now>=datetime.datetime.fromisoformat(p['soft_deadline_utc']):
                self.note_wrapup('Approaching 4-hour deadline; finish current work and summarize')
                body['messages']=[{'role':'system','content':'Operator time limit: no new research tasks; finish current change, save CHECKPOINT.json and summarize actual findings before '+p['deadline_utc']},*body.get('messages',[])]
            return body
        if used+reservation(body)>=p['soft_limit_tokens'] or self.wrap_file.exists():
            self.note_wrapup('Approaching soft limit: finish current mission, checkpoint and summarize; no new research mission')
            instruction=('OPERATOR TOKEN BUDGET: the cumulative token envelope is entering wrap-up. '
                         'Do not start new research or experiments. Finish only the current work, save '
                         'CHECKPOINT.json and a concise summary of actual results, failures and next steps, '
                         'then yield. Native Argus will drain at the mission boundary. '
                         f'Remaining token envelope is at most {max(0,p["hard_limit_tokens"]-used)} including this request.')
            body['messages']=[{'role':'system','content':instruction},*body.get('messages',[])]
        if used+reservation(body)>p['hard_limit_tokens']:
            self.note_wrapup('Next complete request reservation cannot fit hard limit; no API dispatch')
            raise TokenLimitReached('Cumulative token limit: request not sent; preserve checkpoint and stop')
        return body

    def drain_if_requested(self):
        if not self.wrap_file.exists() or self.drain_marker.exists():
            return
        executable=shutil.which('argus-skill')
        if not executable:
            raise RuntimeError('Native Argus CLI unavailable for budget drain')
        env=dict(os.environ,ARGUS_SKILL_HOME=str(self.run/'state'))
        with self.drain_marker.open('x',encoding='utf-8') as marker:
            json.dump(self.status(),marker,indent=2)
        with (self.run/'token_budget_drain.log').open('a',encoding='utf-8') as log:
            subprocess.Popen([executable,'--daemon-stop','--drain'],cwd=self.run/'workspace',
                             env=env,stdout=log,stderr=subprocess.STDOUT,
                             creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
