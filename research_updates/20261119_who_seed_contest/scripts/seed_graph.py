"""Ground a first-pass responsibility contest in events that the original Who&When model actually saw."""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from hashlib import sha256
import re
from unittest.mock import patch


ARMS = ('control','graph','no_rival','no_outcome')
RELATIONS = {'propagation','replacement','independent','joint','unclear'}
FORMAT_MARK = 'Return exactly one JSON object with these fields:'
COMMON = ('Treat the logged messages as observations. Attribute the failure using the displayed step numbers and speakers. '
          'Distinguish an actual consequential mistake from a tentative suggestion that was corrected. '
          'Return one compact JSON object. First record your provisional best source as top-level agent, step, reason, quote. '
          'The quote is a short exact substring of that event and the reason states the mistaken decision in one sentence. ')
RIVAL = ('Add rival, an object with agent, step, reason, quote, for the strongest different event that could be responsible, '
         'or null if there is no credible rival. Compare their causal roles. Report relation as propagation when one passes on the other\'s '
         'mistake, replacement when a later independent decision supersedes the earlier one, independent when only one of two '
         'different causes accounts for the failure, joint when both are necessary, or unclear. '
         'Set choice to first or rival. Select the origin for propagation, the superseding error for replacement, the decisive '
         'source for independent causes and the earlier material error for joint causes. ')
OUTCOME = ('Add outcome with step and quote. Bind it to a substantive observed result, failed check, wrong answer, or unresolved '
           'blocker in one of the last three nonempty events. Prefer a result over a completion marker. Trace the chosen source '
           'to that result and check whether correcting the proposed source would remove the observed failure. ')
CLOSE = 'Copy brief contiguous text for every quote. Use recorded speakers and zero-based steps. Return only JSON.'


def seed_messages(original, template, public, group, stage, arm):
    built=original(public,group,stage)
    if stage!='seed' or arm=='control': return built
    if arm not in ARMS: raise ValueError('Unknown treatment')
    after=template()['after_seed']
    assert after.count(FORMAT_MARK)==1 and built['messages'][-1]['content'].endswith(after)
    old_format=FORMAT_MARK+after.split(FORMAT_MARK,1)[1]
    instructions=COMMON+(RIVAL if arm!='no_rival' else '')+(OUTCOME if arm!='no_outcome' else '')+CLOSE
    output=deepcopy(built)
    output['messages'][-1]['content']=output['messages'][-1]['content'][:-len(old_format)]+'\n'+instructions+'\n'
    return output


def source(history,node, *, outcome=False):
    if not isinstance(node,dict): return None
    i=node.get('step'); q=node.get('quote')
    if type(i) is not int or not 0<=i<len(history) or not isinstance(q,str): return None
    event=history[i]; text=event['content']; q=q.strip()
    if not 3<=len(q)<=240 or not any(c.isalnum() for c in q): return None
    left=text.find(q)
    if left<0 or text.find(q,left+1)>=0: return None
    agent=event.get('name') or event.get('role')
    if outcome:
        recent=[j for j,e in enumerate(history) if e['content'].strip()][-3:]
        words=re.findall(r'[^\W_]+',q.casefold())
        if i not in recent or not set(words)-{'terminate','terminated','complete','completed','done','run','sh','scenario','py'}:
            return None
    elif node.get('agent')!=agent or not isinstance(node.get('reason'),str) or not node['reason'].strip():
        return None
    return dict(agent=agent,step=i,start=left,end=left+len(q),sha256=sha256(q.encode()).hexdigest())


def record(parsed, history, arm):
    basic={}
    if isinstance(parsed,dict) and type(parsed.get('step')) is int and 0<=parsed['step']<len(history) and isinstance(parsed.get('agent'),str) and parsed['agent'].strip() and isinstance(parsed.get('reason'),str):
        basic={k:parsed[k] for k in ('agent','step','reason')}
    result=dict(seed=basic,provisional=basic,nodes={},edges=[],status='invalid_seed' if not basic else 'provisional',relation=None,choice=None)
    if not basic or arm=='control': return result
    nodes=result['nodes']; first=source(history,parsed)
    if first: nodes['first']=first
    has_rival=arm!='no_rival'; has_outcome=arm!='no_outcome'
    if has_outcome:
        endpoint=source(history,parsed.get('outcome'),outcome=True)
        if endpoint: nodes['outcome']=endpoint
    if has_rival:
        alt=source(history,parsed.get('rival'))
        if alt and first and alt['step']!=first['step']: nodes['rival']=alt
    if not first:
        result['status']='unbound_first'; return result
    if not has_rival:
        if 'outcome' in nodes and nodes['outcome']['step']>=first['step']:
            result.update(status='single_bound',edges=[['first','proposed_cause','outcome']])
        else: result['status']='unbound_outcome'
        return result
    choice=parsed.get('choice'); rel=parsed.get('relation')
    result.update(choice=choice if choice in ('first','rival') else None,relation=rel if isinstance(rel,str) and rel in RELATIONS else None)
    if 'rival' not in nodes:
        result['status']='unbound_rival'; return result
    if result['choice'] is None or not result['relation'] or rel=='unclear':
        result['status']='unresolved_contest';return result
    other='rival' if choice=='first' else 'first'
    picked=nodes[choice]['step']; later=nodes[other]['step']
    if (rel in ('propagation','joint') and picked>=later) or (rel=='replacement' and picked<=later):
        result['status']='contradictory_order'; return result
    if has_outcome:
        terminal=nodes.get('outcome')
        minimum=max(picked,later) if rel in ('propagation','joint') else picked
        if not terminal or terminal['step']<minimum:
            result['status']='unbound_outcome'; return result
        at_terminal=[n for n in ([choice,other] if rel in ('propagation','joint') else [choice]) if nodes[n]['step']==terminal['step']]
        if any(terminal['start']<nodes[n]['end'] for n in at_terminal):
            result['status']='outcome_precedes_action';return result
    edges=[]
    if rel=='propagation': edges.append([choice,'propagates_to',other])
    if rel=='replacement': edges.append([other,'superseded_by',choice])
    if has_outcome:
        sources=[choice,other] if rel=='joint' else [other if rel=='propagation' else choice]
        edges.extend([[node,'required_for' if rel=='joint' else 'proposed_cause','outcome'] for node in sources])
    result.update(edges=edges,status='selected_'+choice)
    if choice=='rival': result['seed']={k:parsed['rival'][k] for k in ('agent','step','reason')}
    return result


@contextmanager
def treatment(engine,arm):
    original_messages=engine.io.public_messages; original_seed=engine.e.executable_seed
    def messages(public,group,stage): return seed_messages(original_messages,engine.io.template,public,group,stage,arm)
    def decode(reply,public):
        if arm=='control': return original_seed(reply,public)
        selected=record(reply.parsed,public['history'],arm)['seed']
        if selected: engine.e.native.reject_gold(selected)
        return selected
    with ExitStack() as stack:
        stack.enter_context(patch.object(engine.io,'public_messages',messages))
        stack.enter_context(patch.object(engine.e,'executable_seed',decode))
        yield
