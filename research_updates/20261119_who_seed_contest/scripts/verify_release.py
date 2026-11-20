"""Regrade answer-hidden Who&When coordinates and verify evidence spans, paired results and physical fees."""
import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
import importlib.util
import io
import json
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory


def load(path):
    return json.loads(path.read_bytes())


def digest(data):
    return sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf8')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_inputs(kit, protocol):
    metadata = {'CHECKSUMS.json':'source_kit_sha256', 'inputs/public.json':'full_public_sha256',
                'inputs/cohort.json':'cohort_sha256', 'inputs/protocol.json':'original_protocol_sha256'}
    for path, name in metadata.items():
        require(digest((kit / path).read_bytes()) == protocol[name], path)
    signatures = load(kit / 'CHECKSUMS.json')
    for path in ('grading.py', 'execution.py', 'scoring/evaluate.py', 'scoring/labels.json'):
        require(digest((kit / path).read_bytes()) == signatures[path], path)
    public = load(kit / 'inputs/public.json')
    require(len(public) == 184 and all(p['reference_task_answer'].strip() for p in public.values()), 'original answers')
    masked = {c:dict(data, reference_task_answer='') for c, data in public.items()}
    require(digest(canonical(masked)) == protocol['masked_public_sha256'], 'redaction')
    return load(kit / 'inputs/cohort.json'), masked


def check_evidence(row, history, arm):
    graph = row['graph']
    nodes = graph['nodes']
    require(set(nodes) <= {'first','rival','outcome'}, 'node type')
    for kind, node in nodes.items():
        require(set(node) == {'step','agent','start','end','sha256'}, 'unexpected evidence fields')
        index, left, right = (node[k] for k in ('step','start','end'))
        require(0 <= index < len(history), 'step')
        event = history[index]
        text = event['content']
        require(node['agent'] == (event.get('name') or event.get('role')), 'speaker')
        require(0 <= left < right <= len(text) and 3 <= right-left <= 240, 'span')
        quote = text[left:right]
        require(quote.strip() == quote and any(c.isalnum() for c in quote) and
                text.find(quote) == left and text.find(quote, left + 1) < 0 and
                digest(quote.encode('utf8')) == node['sha256'], 'ambiguous or incorrect quote')
        if kind == 'outcome':
            require(index in [i for i,e in enumerate(history) if e['content'].strip()][-3:], 'outcome position')
            words = set(re.findall(r'[^\W_]+',quote.casefold()))
            require(words - {'terminate','terminated','complete','completed','done','run','sh','scenario','py'}, 'empty outcome')
    coordinate = lambda node: {k:node[k] for k in ('agent','step')}
    if 'first' in nodes:
        require(coordinate(nodes['first']) == row['provisional'], 'provisional node')
    if arm in ('control','no_rival'):
        require('rival' not in nodes, 'removed rival')
    if arm in ('control','no_outcome'):
        require('outcome' not in nodes, 'removed endpoint')
    edges, status = [], graph['status']
    selected = row['provisional']
    if status == 'single_bound':
        require(arm == 'no_rival' and nodes['outcome']['step'] >= nodes['first']['step'], 'single source')
        edges = [['first','proposed_cause','outcome']]
    if status in ('selected_first','selected_rival'):
        choice, relation = graph['choice'], graph['relation']
        require(status == 'selected_' + choice and relation in ('propagation','joint','replacement','independent'), 'contest')
        other = 'rival' if choice == 'first' else 'first'
        selected = coordinate(nodes[choice])
        first_step, other_step = selected['step'], nodes[other]['step']
        require(first_step != other_step, 'same source')
        if relation in ('propagation','joint'):
            require(first_step < other_step, 'origin follows transmission')
        if relation == 'replacement':
            require(first_step > other_step, 'replacement precedes original')
            edges.append([other,'superseded_by',choice])
        if relation == 'propagation':
            edges.append([choice,'propagates_to',other])
        if arm == 'graph':
            endpoint = nodes['outcome']
            participants = (choice,other) if relation in ('propagation','joint') else (choice,)
            for key in participants:
                node = nodes[key]
                require(node['step'] < endpoint['step'] or
                        (node['step'] == endpoint['step'] and node['end'] <= endpoint['start']), 'evidence chronology')
            parents = participants if relation == 'joint' else (other if relation == 'propagation' else choice,)
            edges.extend([[p,'required_for' if relation == 'joint' else 'proposed_cause','outcome'] for p in parents])
    require(row['seed'] == selected and graph['edges'] == edges, 'decision or edge')
    if arm == 'graph' and row['seed'] != row['relaxed_endpoint_seed']:
        require(status in ('unbound_outcome','outcome_precedes_action') and graph['choice']=='rival' and
                row['relaxed_endpoint_seed'] == coordinate(nodes['rival']), 'relaxed gate')


def fees_for_cell(rows, records, receipts, seed_keys, caps, seen_ids, unresolved=()):
    by_case = defaultdict(list)
    for receipt in receipts:
        by_case[receipt['case']].append(receipt)
    cases = {r['case'] for r in rows}
    require(set(by_case) <= cases and (unresolved or set(by_case)==cases), 'receipt cohort')
    tokens = Counter()
    stages = Counter()
    models = Counter()
    finishes = Counter()
    phases = {p:dict(calls=0,tokens=0) for p in caps}
    for i, (row, record) in enumerate(zip(rows, records, strict=True)):
        charges = record['charges']
        batch = by_case[row['case']]
        require(len(batch) == len(charges) <= 4 and (charges or unresolved), 'case budget')
        if charges:
            require(charges[0]['stage'] == 'seed' and charges[0]['request'] == seed_keys[i], 'seed request')
        for j,(fee,receipt) in enumerate(zip(charges, batch, strict=True)):
            require(receipt['ordinal']==j and all(fee[k] == receipt[k] for k in fee), 'receipt or ordinal')
            identifier = receipt['response_id_sha256']
            for value in (identifier, fee['request'], fee['response']):
                require(re.fullmatch('[0-9a-f]{64}',value), 'digest')
            require(identifier not in seen_ids, 'shared provider return')
            seen_ids.add(identifier)
            require(receipt['status']=='COMPLETE' and receipt['http_status']==200 and receipt['model']=='deepseek-flash', 'provider')
            usage = receipt['usage']
            require(usage['prompt_tokens'] + usage['completion_tokens'] == usage['total_tokens'] == fee['tokens']
                    and 0 < fee['tokens'] <= fee['reserve'], 'token account')
            for key in ('prompt_tokens','completion_tokens','total_tokens','prompt_cache_hit_tokens','prompt_cache_miss_tokens'):
                tokens[key] += usage.get(key,0)
            phases[row['phase']]['calls'] += 1
            phases[row['phase']]['tokens'] += fee['tokens']
            stages[fee['stage']] += 1
            models[receipt['model']] += 1
            finishes[receipt['finish_reason']] += 1
    for phase,count in phases.items():
        pending=[u for u in unresolved if u['phase']==phase]
        require(count['calls']+len(pending)<=caps[phase]['calls'] and
                count['tokens']+sum(u['reserve'] for u in pending)<=caps[phase]['tokens'], 'phase budget')
    require(len({(u['case'],u['ordinal']) for u in unresolved})==len(unresolved),'duplicated missing dispatch')
    for u in unresolved:
        index=next(i for i,r in enumerate(rows) if r['case']==u['case'])
        require(u['status']=='UNKNOWN' and u['ordinal']==len(by_case[u['case']])<4 and rows[index]['phase']==u['phase'] and
                re.fullmatch('[0-9a-f]{64}',u['request']) and u['reserve']>0,'unresolved dispatch')
        if u['ordinal']==0:
            require(u['stage']=='seed' and u['request']==seed_keys[index],'unresolved first request')
    return dict(calls=len(receipts), usage=dict(tokens), phases=phases, stages=dict(stages),
                model=dict(models), finish_reason=dict(finishes))


def grade(kit, rows, records, stage, folder):
    from execution import seal
    from grading import grade_decisions
    folder.mkdir(parents=True,exist_ok=True)
    predictions = {r['case']:r[stage] for r in records}
    seal(folder/'predictions.json',[dict(case=k,decision=v) for k,v in predictions.items()])
    return grade_decisions(kit,folder,rows,predictions)


def effects(rows, before, after):
    from grading import paired
    return paired(rows,before,after)['official_text']


def grouped_status(records, scores):
    grouped = {}
    for r in records:
        status = r['graph']['status']
        group = grouped.setdefault(status,dict(n=0,changed=0,gained=0,lost=0))
        group['n'] += 1
        if r['provisional'] != r['seed']:
            group['changed'] += 1
            a,b = [scores[k]['by_case'][r['case']]['official_text']['joint'] for k in ('provisional','seed')]
            group['gained'] += int(b and not a)
            group['lost'] += int(a and not b)
    return grouped


def candidate_coverage(kit,rows,records,scores,folder):
    projected=[]
    for r in records:
        node=r['graph']['nodes'].get('rival')
        projected.append(dict(case=r['case'],candidate={key:node[key] for key in ('agent','step')} if node else None))
    rival=grade(kit,rows,projected,'candidate',folder)
    groups={}
    for r,item in zip(rows,records,strict=True):
        c=r['case']
        first,alt,chosen,final=(stage['by_case'][c]['official_text']['joint']
                                for stage in (scores['provisional'],rival,scores['seed'],scores['final']))
        for name in ('all',r['phase'],r['group']):
            counts=groups.setdefault(name,Counter())
            counts['n']+=1
            counts['first_or_bound_rival_correct']+=int(first or alt)
            counts['first_only']+=int(first and not alt)
            counts['bound_rival_only']+=int(alt and not first)
            counts['neither_candidate_correct']+=int(not first and not alt)
            counts['right_candidate_not_selected']+=int((first or alt) and not chosen)
            counts['rival_only_chosen']+=int(alt and not first and chosen)
            counts['final_correct_outside_candidates']+=int(final and not (first or alt))
            counts['right_candidate_lost_at_final']+=int((first or alt) and not final)
            counts['returned_bound_rival']+=int('rival' in item['graph']['nodes'])
    return {name:dict(values) for name,values in groups.items()}


def paired_contrast(rows, first, other):
    return {group:effects([r for r in rows if group=='all' or group in (r['phase'],r['group'])],first,other)
            for group in ('all','calibration','evaluation','Algorithm-Generated','Hand-Crafted')}


def bootstrap(rows, scores, repeats):
    # Three draws for the same trajectory belong to a single resampling unit.
    changes = []
    for row in rows:
        case = row['case']
        changes.append(sum(int(scores[t+'_graph']['final']['by_case'][case]['official_text']['joint']) -
                           int(scores[t+'_control']['final']['by_case'][case]['official_text']['joint']) for t in repeats))
    rng = random.Random(20261119)
    n = len(rows)
    dist = sorted(100 * sum(rng.choices(changes,k=n))/(n*len(repeats)) for _ in range(4000))
    return dict(task_clusters=n,repeats=len(repeats),resamples=4000,seed=20261119,
                mean_pp=100*sum(changes)/(n*len(repeats)),percentile_95_pp=[dist[99],dist[3899]])


def repeat_agreement(cells,coordinates,scores):
    result={}
    for stage in ('seed','final'):
        included=[c for c in cells if stage in scores[c]]
        draws=[coordinates[cell] for cell in included]
        if not draws:
            continue
        common=sum(all(r[stage]==group[0][stage] for r in group[1:]) for group in zip(*draws,strict=True))
        pairs={}
        for i,left in enumerate(draws):
            for j,right in enumerate(draws[i+1:],start=i+1):
                pairs[included[i][0]+included[j][0]]=sum(a[stage]==b[stage] for a,b in zip(left,right,strict=True))
        result[stage]=dict(cells=included,all_draws_same=common,pairs=pairs)
    return result


def calculate(kit, protocol, preflight, coordinates, receipts, scoring, supplement, interruptions):
    rows, public = check_inputs(kit, protocol)
    sys.path.insert(0, str(kit))
    seen, cells, scores = set(), {}, {}
    planned=protocol['cells']+supplement['cells']
    require(set(coordinates)==set(receipts)==set(planned) and set(interruptions)<=set(planned), 'scheduled cells')
    require(supplement['base_protocol']==digest(canonical(protocol)) and supplement['cells']==['D_control','D_graph'],'supplement')
    require(preflight['protocol_sha256']==digest(canonical(protocol)) and preflight['nonempty_reference_answers_removed']==184,
            'preregistration')
    for cell in planned:
        arm = cell.split('_',1)[1]
        records = coordinates[cell]
        unresolved=interruptions.get(cell,[])
        for row,record in zip(rows,records,strict=True):
            require(all(row[k]==record[k] for k in ('case','phase','group')), 'case identity or order')
            if record['graph'] is None:
                require(unresolved and not record['charges'] and record['seed'] is None,'absent first request')
            else:
                check_evidence(record,public[row['case']]['history'],arm)
            if unresolved:
                require(record['terminal'] is None and record['final'] is None,'imputed interruption')
        physical = fees_for_cell(rows,records,receipts[cell],preflight['seed_request_sets'][arm]['seed_keys'],
                                 protocol['phase_caps'],seen,unresolved)
        if unresolved:
            available=sum(r['graph'] is not None for r in records)
            stages=('provisional','seed') if available==len(rows) else ()
            s={k:grade(kit,rows,records,k,scoring/cell/k) for k in stages}
            scores[cell]=s
            cells[cell]=dict(complete=False,groups={k:v['groups'] for k,v in s.items()},physical=physical,
                             verified_seed_returns=available,unresolved=unresolved)
            continue
        stages = ['provisional','seed','terminal','final']
        if arm=='graph':
            stages.append('relaxed_endpoint_seed')
        s = {k:grade(kit,rows,records,k,scoring/cell/k) for k in stages}
        scores[cell] = s
        mechanisms = dict(status=grouped_status(records,s),
                          accepted_relations=dict(Counter(r['graph']['relation'] for r in records
                                                         if r['graph']['status'] in ('selected_first','selected_rival'))),
                          bound_nodes=dict(Counter(k for r in records for k in r['graph']['nodes'])),
                          retained_rules=dict(Counter(r['retention_rule'] for r in records if r['retention_rule'])),
                          seed_vs_provisional=effects(rows,s['provisional'],s['seed']),
                          final_vs_terminal=effects(rows,s['terminal'],s['final']),
                          final_vs_seed=effects(rows,s['seed'],s['final']))
        if arm=='graph':
            mechanisms['strict_vs_relaxed']=effects(rows,s['relaxed_endpoint_seed'],s['seed'])
            mechanisms['endpoint_vetoes']=[r['case'] for r in records if r['seed']!=r['relaxed_endpoint_seed']]
            mechanisms['candidate_coverage']=candidate_coverage(kit,rows,records,s,scoring/cell/'bound_rival')
        cells[cell]=dict(complete=True,groups={k:v['groups'] for k,v in s.items()},physical=physical,mechanisms=mechanisms)
    contrasts = {}
    missing=[]
    for repeat in ('A','B','C','D'):
        graph = scores[repeat+'_graph'].get('final')
        for arm in ('control','no_rival','no_outcome'):
            if repeat+'_'+arm in scores:
                key=repeat+'_'+arm+'_to_graph'
                other=scores[repeat+'_'+arm].get('final')
                if graph and other:
                    contrasts[key]=paired_contrast(rows,other,graph)
                else:
                    missing.append(key)
    positive = []
    for repeat in ('A','B','C'):
        p = contrasts.get(repeat+'_control_to_graph',{}).get('all')
        if p and len(p['gained']) > len(p['lost']):
            positive.append(repeat)
    def means(names):
        result={}
        for arm in ('control','graph','no_rival','no_outcome'):
            related=[cells[c]['groups']['final'] for c in names if c.split('_',1)[1]==arm and cells[c]['complete']]
            if related:
                result[arm]={g:{m:100*sum(v[g]['official_text'][m] for v in related)/(len(related)*related[0][g]['n'])
                                for m in ('agent','step','joint')} for g in related[0]}
        return result
    pairs=[rep for rep in ('A','B','C','D') if rep+'_control_to_graph' in contrasts]
    original_pairs=[rep for rep in pairs if rep!='D']
    def paired_result(reps):
        selected=[r+'_'+a for r in reps for a in ('control','graph')]
        return dict(repeats=reps,mean_final_pct=means(selected),difference=bootstrap(rows,scores,reps) if reps else None)
    return dict(n=184,scheduled_cells=len(planned),completed_cells=sum(x['complete'] for x in cells.values()),
                cells=cells,contrasts=contrasts,missing_contrasts=missing,mean_final_pct=means(protocol['cells']),
                original_complete_pairs=paired_result(original_pairs),all_complete_pairs=paired_result(pairs),
                stability={arm:repeat_agreement([c for c in protocol['cells'] if c.split('_',1)[1]==arm],coordinates,scores)
                           for arm in ('control','graph','no_rival','no_outcome')},
                coverage=dict(physical_calls=len(seen),tokens=sum(c['physical']['usage']['total_tokens'] for c in cells.values()),
                              incomplete_receipts=sum(map(len,interruptions.values())),
                              unknown_reserved_tokens=sum(u['reserve'] for group in interruptions.values() for u in group),
                              independent_provider_ids=True,billed_cny=None),
                promotion=dict(required_wins=3,positive_draws=positive,qualifies=(len(positive)==3)),
                literature_reference=protocol['external'],official_evaluator_sha256=digest((kit/'scoring/evaluate.py').read_bytes()))


def verify(results,kit):
    proof=load(results/'VERIFY.json')
    for name,signature in proof['sha256'].items():
        path=results/name
        require(digest(path.read_bytes())==signature,name)
    protocol=load(results/'PROTOCOL.json')
    require(load(results/'PROTOCOL_FROZEN.json')['sha256']==digest(canonical(protocol)), 'protocol signature')
    for n in ('trial.py','seed_graph.py'):
        require(digest((results/'scripts'/n).read_bytes())==protocol['code'][n],n)
    receipts=load(results/'RECEIPTS_HASHED.json')
    coords=load(results/'COORDINATES.json')
    summary=load(results/'SUMMARY.json')
    interruption=load(results/'INTERRUPTIONS.json')
    supplement=load(results/'SUPPLEMENT.json')
    require(supplement['script_sha256']==digest((results/'scripts/supplement.py').read_bytes()),'supplement code')
    with TemporaryDirectory() as temp:
        rebuilt=calculate(kit,protocol,load(results/'PREFLIGHT.json'),coords,receipts,Path(temp),supplement,interruption)
        require(rebuilt==summary,'independent score, span, receipt or paired comparison')
        # Directly invoke the public score function on original per-file labels for each final subset.
        spec=importlib.util.spec_from_file_location('independent_official',kit/'scoring/evaluate.py')
        official=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official)
        rows=load(kit/'inputs/cohort.json')
        labels=load(kit/'scoring/labels.json')
        for subset in ('Hand-Crafted','Algorithm-Generated'):
            root=Path(temp)/'official'/subset
            root.mkdir(parents=True)
            selected=[r for r in rows if r['group']==subset]
            for row in selected:
                (root/row['filename']).write_bytes(canonical(labels[row['case']]))
            for cell in protocol['cells']+supplement['cells']:
                if not summary['cells'][cell]['complete']:
                    continue
                target=Path(temp)/cell/'final'/('OFFICIAL_'+subset+'.txt')
                with redirect_stdout(io.StringIO()):
                    pred=official.read_predictions(str(target))
                    actual=official.evaluate_accuracy(pred,str(root),len(selected))
                expected=summary['cells'][cell]['groups']['final'][subset]['official_text']
                require(all(abs(measured-100*expected[k]/len(selected))<1e-9 for measured,k in zip(actual,('agent','step'))),
                        'official aggregate discrepancy')
        sys.path.insert(0,str(results/'scripts'))
        from audit_speaker import scores as rebuild_speaker_scores
        from speaker_alias import EVENT_ROLE
        speaker_plan=load(results/'SPEAKER_PROTOCOL.json')
        for name,signature in speaker_plan['code'].items():
            require(digest((results/'scripts'/name).read_bytes())==signature,name)
        raw=load(results/'SPEAKER_COORDINATES.json')
        frozen=load(results/'SPEAKER_FROZEN.json')
        require(digest(canonical(raw))==frozen['coordinates'] and digest(canonical(speaker_plan))==frozen['protocol'],
                'speaker pre-score signature')
        require(set(raw)==set(speaker_plan['evaluated_cells']),'speaker coverage')
        rows,public=check_inputs(kit,protocol)
        for cell,entries in raw.items():
            for old,item in zip(coords[cell],entries,strict=True):
                if not item['available']:
                    continue
                graph=item['graph']
                require(old['graph']['status']==item['original_status'],'original speaker status')
                def bound_coordinate(raw_coord, role):
                    node=graph['nodes'].get(role)
                    if not node:
                        return raw_coord
                    require(raw_coord and raw_coord['step']==node['step'],'speaker step')
                    if raw_coord['agent']!=node['agent']:
                        tag=EVENT_ROLE.fullmatch(node['agent'])
                        require(role in item['bindings'] and tag and tag.group(1)==raw_coord['agent'],'tagged author')
                    return dict(agent=node['agent'],step=node['step'])
                provisional=bound_coordinate(old['provisional'],'first')
                name='rival' if graph['status']=='selected_rival' else 'first'
                require(name=='rival' or item['candidate']==old['provisional'],'first nominee retained')
                seed=bound_coordinate(item['candidate'],name)
                check_evidence(dict(graph=graph,provisional=provisional,seed=seed,relaxed_endpoint_seed=seed),
                               public[item['case']]['history'],'graph')
        speaker=rebuild_speaker_scores(kit,Path(temp)/'speaker',raw,coords,rows)
        require(speaker==load(results/'SPEAKER_SCORES.json'),'speaker joint and paired counts')
    print(json.dumps(dict(cells=summary['completed_cells'],cases=summary['n'],**summary['coverage'],
                          promoted=summary['promotion']['qualifies']),ensure_ascii=False))


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--results',required=True,type=Path)
    cli.add_argument('--kit',required=True,type=Path)
    args=cli.parse_args()
    verify(args.results.resolve(),args.kit.resolve())
