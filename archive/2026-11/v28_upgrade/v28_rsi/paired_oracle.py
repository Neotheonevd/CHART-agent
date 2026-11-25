"""Experimental common-response oracle across arms of ONE frozen case.

Only exactly identical request occurrence sequences share actual completed
responses. Every arm pays logical model/token cost. Unknown responses are never
stored or retried. This is a variance-control study, not independent deployment.
"""
import copy
from .core import digest


class ResponseBank:
    def __init__(self):self.responses={}


class BankProvider:
    def __init__(self,inner,bank,label):
        self.inner,self.bank,self.label=inner,bank,label
        self.calls=0;self.used_tokens=0;self.positions={};self.events=[];self.last_reuse=None

    def __getattr__(self,name):return getattr(self.inner,name)

    @property
    def actual_used_tokens(self):return self.inner.used_tokens

    def generate(self,request):
        self.last_reuse=None
        body,_=self.inner.prepare(request);key=digest(body)
        index=self.positions.get(key,0);self.positions[key]=index+1
        cached=self.bank.responses.get(key,{}).get(index)
        if cached is not None:
            self.calls+=1;self.used_tokens+=cached['tokens']
            self.last_reuse={'request_hash':key,'occurrence':index,'origin_arm':cached['arm'],
                'origin_journal':cached['journal'],'logical_token_charge':cached['tokens']}
            self.events.append(copy.deepcopy(self.last_reuse))
            if 'error' in cached:raise ValueError(cached['error'])
            return copy.deepcopy(cached['response'])
        before_calls,before_tokens=self.inner.calls,self.inner.used_tokens
        try:
            result=self.inner.generate(request)
        except Exception as exc:
            if self.inner.calls>before_calls:
                self.calls+=1;tokens=self.inner.used_tokens-before_tokens;self.used_tokens+=tokens
                if isinstance(exc,ValueError):
                    self.bank.responses.setdefault(key,{})[index]={'error':str(exc)[:300],
                        'tokens':tokens,'arm':self.label,'journal':getattr(self.inner.config,'journal_path',None)}
            raise
        tokens=self.inner.used_tokens-before_tokens
        self.calls+=1;self.used_tokens+=tokens
        self.bank.responses.setdefault(key,{})[index]={'response':copy.deepcopy(result),
            'tokens':tokens,'arm':self.label,'journal':getattr(self.inner.config,'journal_path',None)}
        return result
