"""Post-seal failure taxonomy and proposal ceiling, never inference selection."""
from study_graph import *
from collections import Counter
from basis_graph import bind,PRIOR,CHOICE
from contextlib import redirect_stdout
import importlib.util
import io

def main(out):
    audit=load(out/'OFFLINE_AUDIT.json');score=load(out/'SCORES.json');pred=load(out/'PREDICTIONS.json')
    assert audit['passed'] and audit['predictions_sha256']==sha(out/'PREDICTIONS.json') and score['audit_sha256']==sha(out/'OFFLINE_AUDIT.json')
    rows=load(out/'COHORT.json');truths={};results={r['case']:r for r in score['per_case']}
    for row in rows:
        assert sha(row['source'])==row['source_sha256'];truths[row['case']]=load(row['source'])
    scorer=Path(r'F:\projects\asi\datasets\Agents_Failure_Attribution\Automated_FA\evaluate.py')
    assert sha(scorer)==score['scorer_sha256']
    spec=importlib.util.spec_from_file_location('diagnostic_official_parser',scorer);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    parsed={name:{} for name in ('seed','route_alternative','coverage_alternative')};export=out/'diagnostic_exports';export.mkdir(exist_ok=True)
    for kind in parsed:
        for group in ('Algorithm-Generated','Hand-Crafted'):
            selected=[r for r in rows if r['group']==group];lines=[]
            for row in selected:
                if kind=='seed':value=load(out/'cases'/row['case']/'SEED.json') if not row['invalid_frozen_seed'] else None
                else:value=pred[row['case']][kind.replace('_alternative','_parent')].get('detail',{}).get('before')
                if value:lines.append(f"Prediction for {row['filename']}:\nAgent Name: {value['agent']}\nStep Number: {value['step']}\n")
            target=export/f'{kind}_{group}.txt';target.write_text('\n'.join(lines),encoding='utf-8')
            with redirect_stdout(io.StringIO()):values=module.read_predictions(str(target))
            for row in selected:parsed[kind][row['case']]=values.get(row['filename'],{})
    syntax=[];reason_counts=Counter();invalid_nodes=[]
    for path in out.rglob('api.json'):
        j=load(path)
        for r in j['receipts']:
            if r.get('output_valid') is not False:continue
            wire=load(path.parent/r['wire_response_file']);content=wire['choices'][0]['message']['content']
            try:obj,end=json.JSONDecoder().raw_decode(content.lstrip());suffix=content.lstrip()[end:]
            except json.JSONDecodeError:suffix=None
            syntax.append(dict(stage=str(path.parent.relative_to(out)),finish_reason=wire['choices'][0].get('finish_reason'),
                completion_tokens=wire['usage'].get('completion_tokens'),complete_object_followed_only_by_extra_closers=bool(suffix and suffix.strip() and set(suffix.strip())<={'}',']'}),
                suffix=suffix if suffix is not None and len(suffix)<20 else None,response_sha256=r['response_sha256']))
    pairs={}
    for stem,parent in [('route','route_off'),('coverage','coverage')]:
        control=stem+'_parent';candidate=stem+'_graph';excluded=[];changes=[];ceiling=Counter();misses=Counter();miss_cases=[]
        for row in rows:
            case=row['case'];old=pred[case][control];new=pred[case][candidate];correct=results[case];gold=truths[case]
            identity=lambda v:None if v['decision'] is None else (v['decision']['agent'],v['decision']['step'])
            if old['status'] in ('completed_invalid','frozen_invalid_seed') or new['status'] in ('completed_invalid','frozen_invalid_seed'):excluded.append(case)
            if identity(old)!=identity(new):
                after=out/'cases'/case/candidate/'after/REQUEST.json';receipt={}
                if after.exists():receipt=json.loads(load(after)['messages'][1]['content']).get('reader_receipt') or {}
                changes.append(dict(case=case,before=identity(old),after=identity(new),before_status=old['status'],after_status=new['status'],
                    before_joint=correct[control]['joint'],after_joint=correct[candidate]['joint'],relation=receipt.get('relation'),
                    handoff=receipt.get('handoff',{}).get('status'),graph=receipt.get('basis_graph',{}).get('status'),graph_reason=receipt.get('basis_graph',{}).get('reason')))
            seed=load(out/'cases'/case/'SEED.json')
            raw_seed_match=bool(isinstance(seed,dict) and str(seed.get('step'))==str(gold['mistake_step']) and str(seed.get('agent'))==str(gold['mistake_agent']))
            ceiling['nonexecutable_seed_fields_match']+=bool(raw_seed_match and row['invalid_frozen_seed'])
            parsed_seed=parsed['seed'][case]
            seed_correct=parsed_seed.get('predicted_agent')==str(gold['mistake_agent']) and parsed_seed.get('predicted_step')==str(gold['mistake_step'])
            ceiling['raw_seed_fields_match_but_official_parser_miss']+=bool(raw_seed_match and not seed_correct)
            alternative=old.get('detail',{}).get('before',{})
            parsed_alt=parsed[stem+'_alternative'][case]
            alt_correct=parsed_alt.get('predicted_agent')==str(gold['mistake_agent']) and parsed_alt.get('predicted_step')==str(gold['mistake_step'])
            ceiling['executable_seed_correct']+=seed_correct;ceiling['alternative_correct']+=alt_correct
            ceiling['correct_alternative_when_seed_wrong']+=bool(alt_correct and not seed_correct)
            ceiling['frozen_seed_or_proposed_alternative_joint']+=bool(seed_correct or alt_correct)
            if alt_correct:ceiling['correct_alternative_'+('earlier' if alternative['step']<seed['step'] else 'later')]+=1
            if alt_correct and not seed_correct and not correct[control]['joint']:
                oldfinal=PARENT/'cases'/case/parent/'after/REQUEST.json';oldreceipt={}
                if oldfinal.exists():oldreceipt=json.loads(load(oldfinal)['messages'][1]['content']).get('reader_receipt') or {}
                misses[old['status']]+=1;miss_cases.append({'case':case,'status':old['status'],'alternative_position':'earlier' if alternative['step']<seed['step'] else 'later',
                    'relation':oldreceipt.get('relation'),'reader_direction':oldreceipt.get('direction'),'handoff':oldreceipt.get('handoff',{}).get('status')})
            final=out/'cases'/case/candidate/'after/REQUEST.json';reader=out/'cases'/case/candidate/'judge/RESULT.json'
            if final.exists() and reader.exists():
                packet=json.loads(load(final)['messages'][1]['content']);receipt=packet.get('reader_receipt') or {};graph=receipt.get('basis_graph') or {}
                if graph.get('status')=='invalid':
                    raw=load(reader).get('a') or {};g=raw.get('basis_graph') or {};sources=packet['source_windows'];pair=packet['candidate_steps']
                    node_reasons={}
                    for role,kinds,allowed in [('prior',PRIOR,{k for k,v in sources.items() if v['step']==pair['incumbent']}),
                                               ('choice',CHOICE,{k for k,v in sources.items() if v['step']==pair['alternative']}),
                                               ('use',None,{receipt['consumer']})]:
                        node=g.get(role)
                        if bind(node,sources,allowed,kinds) is None:
                            if not isinstance(node,dict):reason='missing_node'
                            elif kinds and (not isinstance(node.get('kind'),str) or node.get('kind') not in kinds):reason='invalid_kind:'+str(node.get('kind'))
                            elif not isinstance(node.get('quote'),str):reason='missing_quote'
                            elif not 4<=len(node['quote'].strip())<=220:reason='quote_length'
                            else:reason='quote_absent_from_allowed_step'
                            node_reasons[role]=reason;reason_counts[role+':'+reason]+=1
                    invalid_nodes.append({'case':case,'arm':candidate,'graph_reason':graph.get('reason'),'node_reasons':node_reasons})
        retained=[r for r in score['per_case'] if r['case'] not in excluded]
        sensitivity={'n':len(retained),'parent_joint':sum(r[control]['joint'] for r in retained),'candidate_joint':sum(r[candidate]['joint'] for r in retained),'excluded':excluded,
            'meaning':'Posthoc same-case format-failure sensitivity only. Primary184 score is unchanged and all losses remain reported.'}
        pairs[stem]=dict(primary=score['paired'][stem],changed_predictions=changes,format_sensitivity=sensitivity,
            oracle_diagnostic=dict(ceiling),missed_correct_alternatives_by_gate=dict(misses),missed_correct_alternative_cases=miss_cases,
            oracle_warning='This uses attribution labels only after prediction sealing to diagnose proposal coverage. It is an unattainable selection oracle, not a model score or permitted runtime selector.')
    report=dict(passed=True,n=184,pairs=pairs,invalid_new_reader_responses=syntax,unbound_node_counts=dict(reason_counts),invalid_graphs=invalid_nodes,
        disposition='Reject this graph version as an effective optimization; retain original72/184 method and all negative results.',
        scope='Posthoc development diagnosis; no new API calls, no silent syntax repair, no changed predictions.',
        audit_sha256=sha(out/'OFFLINE_AUDIT.json'),predictions_sha256=sha(out/'PREDICTIONS.json'))
    save(ROOT/'reports/WHO_BASIS_GRAPH184_DIAGNOSIS_20261117.json',report)
    print(json.dumps({'pairs':{k:{x:v[x] for x in ('format_sensitivity','oracle_diagnostic','missed_correct_alternatives_by_gate')} for k,v in pairs.items()},
        'invalid_new_reader_responses':len(syntax),'extra_closers':sum(x['complete_object_followed_only_by_extra_closers'] for x in syntax),'unbound_node_counts':dict(reason_counts)},ensure_ascii=False))

if __name__=='__main__':main(Path(sys.argv[1]).resolve())
