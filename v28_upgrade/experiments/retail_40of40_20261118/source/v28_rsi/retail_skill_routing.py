"""Retrieve skills by visible goal scope; expose address candidates from actual receipts."""
import json,re

SCOPES={'return':r'\breturn(?:s|ed|ing)?\b','exchange':r'\bexchang\w*\b',
        'cancel':r'\bcancel\w*\b','address':r'\baddress\w*\b|\bshipping\b',
        'modify':r'\bmodif\w*\b|\bvariant\w*\b|\bspecs?\b|\bswap\w*\b'}

def scopes(text):return {k for k,v in SCOPES.items() if re.search(v,text,re.I)}

def select_skills(active,sources):
    users=[m.get('content','') or '' for m in sources.values() if m.get('role')=='user']
    recent='\n'.join(users[-3:]);current=scopes(recent)
    chosen={};audit=[]
    for key,record in active.items():
        skill=scopes(record.get('rule',''))
        overlap=current & skill
        valid=bool(overlap) and record.get('validated') is True
        audit.append({'key':key,'selected':valid,'current_scopes':sorted(current),'skill_scopes':sorted(skill),
                      'reason':'overlapping_visible_goal' if valid else 'no_matching_goal_or_invalid'})
        if valid:chosen[key]=record
    return chosen,audit

def address_candidates(sources):
    result=[]
    for sid,m in sources.items():
        if m.get('role')!='tool':continue
        try:v=json.loads(m.get('content',''))
        except (ValueError,TypeError):continue
        if isinstance(v,dict) and isinstance(v.get('address'),dict):
            result.append({'source':sid,'user_id':v.get('user_id'),'order_id':v.get('order_id'),
                           'address':v['address'],'status':'observed_candidate_not_user_consent'})
    return result
