"""Check concrete public probe predictions before passing them to repair."""
import re


PERMISSIONS = re.compile(r"App '([^']+)' has permission for: (.+)\.")
NO_PERMISSIONS = re.compile(r"App '([^']+)' currently has no permissions granted\.")


def observed_permissions(query, observation):
    if query.get('name') != 'check_app_permissions' or not isinstance(observation, dict):
        return None
    text=observation.get('text')
    if not isinstance(text,str):return None
    match=PERMISSIONS.fullmatch(text.strip())
    if match and match[1]==query.get('arguments',{}).get('app_name'):
        return {item.strip().casefold() for item in match[2].split(',') if item.strip()}
    match=NO_PERMISSIONS.fullmatch(text.strip())
    if match and match[1]==query.get('arguments',{}).get('app_name'):
        return set()
    return None


def comparison_status(query, observation, test):
    """Return observed support for a predeclared predicate, or leave both hypotheses open."""
    permissions=observed_permissions(query,observation)
    if not isinstance(test,dict) or set(test)!={'kind','value','a_when_true'}:
        return {'status':'undetermined','observed_permissions':sorted(permissions) if permissions is not None else None}
    value=test.get('value'); a_when_true=test.get('a_when_true'); kind=test.get('kind')
    if not isinstance(value,str) or not 1<=len(value.strip())<=100 or type(a_when_true) is not bool:
        return {'status':'undetermined'}
    text=observation.get('text') if isinstance(observation,dict) else None
    truth=None
    if kind=='permission_member' and permissions is not None:
        truth=value.strip().casefold() in permissions
    elif kind=='exact_response' and isinstance(text,str):
        # A literal match is sufficient for this hypothesis. A different response can
        # reflect a tool error or a third state and does not establish its competitor.
        truth=True if text.strip().casefold()==value.strip().casefold() else None
    return {'status':'undetermined' if truth is None else 'predicate_matches_a' if truth==a_when_true else 'predicate_matches_b',
            'test':test,'predicate_value':truth,
            'observed_permissions':sorted(permissions) if permissions is not None else None}
