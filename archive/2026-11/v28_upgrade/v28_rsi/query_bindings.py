"""Ground diagnostic identifiers in public requirements or real tool returns.

Schema examples, previous model claims and attempted arguments do not bind an
identifier. A failed lookup also cannot establish that an entity exists.
"""
import json
import re


def _text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _successful_text(value):
    if not isinstance(value, (str, dict, list)):
        return ''
    if isinstance(value, dict) and (value.get('query_error') or value.get('error')):
        return ''
    text = _text(value)
    if re.search(r'not found|does not exist|doesn.t exist|unknown (?:id|customer|line)|invalid (?:id|customer|line)', text, re.I):
        return ''
    return text


def unbound_query_fields(agent, query):
    if not isinstance(query, dict) or not isinstance(query.get('arguments'), dict):
        return []  # Original API validates malformed requests.
    public = getattr(agent.env, 'public_instructions', {})
    texts = [_text(public), _text(getattr(agent, 'initial_public_diagnostics', {}))]
    for row in agent.records:
        if row.get('stage') in {'read_only_tool_observation', 'post_intervention_observation'}:
            observed = row.get('observation', {})
            if isinstance(observed, dict):
                texts.append(_successful_text(observed.get('text', observed)))
        elif row.get('stage') == 'actual_evaluation':
            outcome = row['receipt'].get('outcome', {})
            texts.append(_text(outcome.get('public_diagnostics', {})))
            for result in outcome.get('tool_results', []):
                texts.append(_successful_text(result.get('result')))
    corpus = '\n'.join(texts)
    unbound = []
    for name, value in query['arguments'].items():
        if not (name == 'id' or name.endswith('_id') or name.endswith('_ids') or name == 'app_name'):
            continue
        values = value if isinstance(value, list) else [value]
        for item in values:
            if isinstance(item, (str, int)) and not re.search(
                    r'(?<![\w])' + re.escape(str(item)) + r'(?![\w])', corpus):
                unbound.append(name)
                break
    return unbound
