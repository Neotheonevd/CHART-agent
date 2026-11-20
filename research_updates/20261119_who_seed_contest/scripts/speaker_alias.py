"""Allow an exact author of a tagged transcript event to bind its quoted evidence."""
from copy import deepcopy
import re

from seed_graph import record

EVENT_ROLE = re.compile(r'([^()\n]+?) \((?:thought|termination condition|-> [^()\n]+)\)')


def author_binding(node, history, normalize):
    if not isinstance(node,dict) or type(node.get('step')) is not int or not 0<=node['step']<len(history):
        return None
    event=history[node['step']]
    role=event.get('role')
    if event.get('name') or not isinstance(role,str):
        return None
    tag=EVENT_ROLE.fullmatch(role)
    if tag and node.get('agent')==tag.group(1)==normalize(role):
        return role
    return None


def contest(parsed,history,normalize):
    """Bind raw event labels for proof only. The emitted nominee retains the model's original agent and step."""
    prior=record(parsed,history,'graph')
    if not prior['provisional']:
        return prior,[]
    bound=deepcopy(parsed)
    granted=[]
    for kind,node in (('first',bound),('rival',bound.get('rival'))):
        physical=author_binding(node,history,normalize)
        if physical:
            node['agent']=physical
            granted.append(kind)
    result=record(bound,history,'graph')
    result['provisional']=prior['provisional']
    if result['status']=='selected_rival':
        result['seed']={k:parsed['rival'][k] for k in ('agent','step','reason')}
    else:
        result['seed']=prior['provisional']
    return result,granted
