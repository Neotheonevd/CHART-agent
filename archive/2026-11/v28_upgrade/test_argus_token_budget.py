import json
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from argus_token_budget import TokenBudget,TokenLimitReached,snapshot


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base=Path(self.temp.name)
        self.run=self.base/'studies/argus_reader_handoff_116'
        (self.run/'workspace').mkdir(parents=True)
        (self.run/'state').mkdir()
        self.db=self.run/'research_ledger/ledger.sqlite3'
        self.db.parent.mkdir()
        with closing(sqlite3.connect(self.db)) as db,db:
            db.execute('CREATE TABLE calls(tokens INTEGER,reserved INTEGER,state TEXT)')
            db.execute("INSERT INTO calls VALUES(100,200,'complete')")
        self.baseline=snapshot(self.base)
        self.write_policy()
        self.budget=TokenBudget(self.base,self.run)

    def write_policy(self):
        (self.base/'ARGUS_TOKEN_POLICY.json').write_text(json.dumps({
            'enabled':True,'hard_limit_tokens':100,'soft_limit_tokens':80,
            'baseline':self.baseline}),encoding='utf-8')

    def add(self,tokens,reserved,state):
        with closing(sqlite3.connect(self.db)) as db,db:
            db.execute('INSERT INTO calls VALUES(?,?,?)',(tokens,reserved,state))

    def test_unknown_and_future_runs_count_across_restart(self):
        self.add(None,30,'unknown')
        other=self.base/'studies/argus_reader_handoff_117/research_ledger'
        other.mkdir(parents=True)
        with closing(sqlite3.connect(other/'ledger.sqlite3')) as db,db:
            db.execute('CREATE TABLE calls(tokens INTEGER,reserved INTEGER,state TEXT)')
            db.execute("INSERT INTO calls VALUES(20,40,'complete')")
        self.assertEqual(TokenBudget(self.base,self.run).used(),50)
        self.assertEqual(TokenBudget(self.base,self.run).used(),50)

    def test_soft_limit_preserves_checkpoint_and_drains_once(self):
        checkpoint=self.run/'workspace/CHECKPOINT.json'
        checkpoint.write_text('existing checkpoint',encoding='utf-8')
        self.add(75,90,'complete')
        body=self.budget.prepare({'messages':[]},lambda req:10)
        self.assertIn('Finish only the current work',body['messages'][0]['content'])
        with patch('argus_token_budget.shutil.which',return_value='argus-skill'),patch('argus_token_budget.subprocess.Popen') as spawn:
            self.budget.drain_if_requested();self.budget.drain_if_requested()
            spawn.assert_called_once()
            self.assertEqual(spawn.call_args.args[0],['argus-skill','--daemon-stop','--drain'])
        self.assertEqual(checkpoint.read_text('utf-8'),'existing checkpoint')

    def test_full_request_must_fit_before_dispatch(self):
        self.add(90,90,'complete')
        with self.assertRaises(TokenLimitReached):
            self.budget.prepare({'messages':[]},lambda req:11)
        self.assertEqual(self.budget.used(),90)

    def test_missing_baseline_ledger_blocks_instead_of_reset(self):
        self.db.unlink()
        with self.assertRaises(TokenLimitReached):self.budget.used()

    def test_user_pause_blocks_even_when_tokens_available(self):
        p=self.base/'ARGUS_TOKEN_POLICY.json';policy=json.loads(p.read_text('utf-8'))
        policy['paid_requests_paused']=True;p.write_text(json.dumps(policy),encoding='utf-8')
        with self.assertRaises(TokenLimitReached):self.budget.prepare({'messages':[]},lambda r:1)
        self.assertEqual(self.budget.used(),0)


if __name__=='__main__':unittest.main()
