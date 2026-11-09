"""Full frozen Who&When comparison, cumulative fixed versus recursive prompts.

One original-v28 comparison per case/arm; original evidence and SYSTEM remain.
No attribution labels enter inference or updates. Score only after final seal.
"""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import hashlib
import os
import re
from pathlib import Path
import threading

from run_attribution import HERE, save, load_config, provider, HTTPConfig, HTTPDiagnosisProvider
from v28_rsi.core import digest, V28Checkpoint
from v28_rsi.correctable_policy import CorrectablePolicy
from v28_rsi.program_runtime import ImprovementProgram

OLD = Path('C:/Users/Lenovo/Desktop/CODA-ReID/research/corex/autoresearch_records/argus_trial_20261011_000028')
WHO = Path('C:/Users/Lenovo/Desktop/CODA-ReID/tmp/joint_repair_benchmark/whowhen/full_data')
ARMS = ('fixed', 'recursive')
BLOCK = 16
MAX_CALLS = 412
MAX_TOKENS = 8000000
RECOVERY_SOURCE = 'who184_accumulation_56'
WORKERS = 2


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def study(name):
    root = (HERE/'studies').resolve()
    path = (root/name).resolve()
    if path.parent != root:
        raise ValueError('Study must remain inside the project')
    return path


def unknowns():
    return {r['request_hash'] for p in (HERE/'studies').rglob('api.json')
            for r in read(p).get('receipts', []) if r.get('status') in {'UNKNOWN','IN_FLIGHT'}}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def prepare(args):
    out = study(args.run)
    requests = read(HERE/'data/original_requests.json')['requests']
    assert len(requests) == 184 and len({r['case'] for r in requests}) == 184
    files = {p.stem: p for p in WHO.rglob('*.json')}
    rows = []
    for entry in requests:
        case = entry['case']
        raw = OLD/'cases'/case/'response.json'
        prediction = OLD/'cases'/case/'prediction.json'
        rows.append({'case': case, 'public_path': str(files[case]),
            'input_sha256': sha(files[case]), 'request': entry['request'],
            'baseline': read(prediction), 'baseline_response': read(raw),
            'baseline_prediction_sha256': sha(prediction), 'baseline_response_sha256': sha(raw)})
    rows.sort(key=lambda r: digest({'case': r['case'], 'order': 'who184-cumulative-v1'}))
    out.mkdir(exist_ok=False)
    save(out/'COHORT.json', rows)
    source = study(RECOVERY_SOURCE)
    if source.exists() and source != out:
        ledger = read(source/'GLOBAL_LEDGER.json')
        prior=ledger.get('recovery_prefix_cost',{})
        sources=[RECOVERY_SOURCE]
        if prior.get('source'):
            sources.insert(0,prior['source'])
        save(out/'RECOVERY_PREFIX.json', {'source':RECOVERY_SOURCE,
            'frozen_predictions_sha256':sha(source/'PREDICTIONS_FROZEN.json'),
            'cache_sources':{name:{p.relative_to(study(name)).as_posix():sha(p)
                for pattern in ('**/api.json','**/UPDATE.json','**/PREDICTION.json')
                for p in study(name).glob(pattern)} for name in sources},
            'known_tokens':ledger['known_tokens']+prior.get('known_tokens',0),
            'reserved_tokens':ledger['reserved_or_inflight_tokens']+prior.get('reserved_tokens',0),
            'physical_calls':ledger['physical_calls']+prior.get('physical_calls',0),
            'interpretation':'Exact COMPLETE comparison and updater responses are reused by prepared-body hash. Prior incomplete scores do not inform policy construction. Interrupted runs remain preserved.'})
    code = {}
    for path in [Path(__file__), HERE/'run_attribution.py',
                 *list((HERE/'v28_rsi').rglob('*.py')),
                 HERE.parent/'upgrade_v2/runtime/http_provider.py',
                 HERE.parent/'upgrade_v2/runtime/corex_runtime.py']:
        rel = path.relative_to(HERE.parent).as_posix()
        target = out/'code_snapshot'/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        code[rel] = sha(path)
    save(out/'PROTOCOL.json', {'code': code, 'denominator': 184, 'block_size': BLOCK,
        'max_new_calls': MAX_CALLS, 'max_new_tokens': MAX_TOKENS,
        'arms': ['cached_original_v28', *ARMS],
        'mechanism': 'Accumulate Judger/relationship comparison lessons and conditional corrections. Fixed updater takes two ordinary updates; recursive takes one updater update and one actual successor task update per completed16-case block. No update after final block.',
        'comparison': 'Each new arm has one comparison call per case; same immutable source, population and original v28 SYSTEM. This first full run tests attribution comparison, not an upgrade of source acquisition or native repair.',
        'reuse': 'Identical original requests reuse complete original responses; identical requests between arms share complete responses with full logical token charges. Historical-model conditional development evidence, not independent replication.',
        'feedback': 'Only original source witnesses and untrusted predictions. No attribution gold, no accuracy feedback until all184 predictions frozen. Complete source cards selected atomically; no prefix truncation of evidence arrays.',
        'scope': 'Full historical Who&When184 development benchmark; not unseen test or guaranteed SOTA.',
        'stream_interpretation': 'The two arms begin with the same policy and case order; their memories subsequently diverge. This is a full-system stream comparison, not a same-current-policy one-step meta assay.',
        'warmup': 'First block: both arms perform the same two ordinary updates (exact complete-response coupling). Later blocks: fixed two ordinary updates; recursive revises its updater from its own previous real update attempts, then actually invokes the successor. Equal two learning slots per block.',
        'no_retry': True, 'workers': WORKERS,
        'transport_failures': 'Thread-local HTTPS pooling, retries=0, redirects disabled. No resend of any UNKNOWN body. Isolated unresolved requests remain failures in184 denominator with reserved cost; continue only different requests. Stop at3 consecutive UNKNOWN outcomes or an authentication error.',
        'budget_scope':'8000000tokens/412calls includes interrupted55 cost and its retained UNKNOWN reservation; exact caches charged separately as logical cost.',
        'format_adapter':'The sole harmless echoed discriminator type=json_object is removed and logged before update validation; all other unknown fields remain invalid. Each call exposes only its active target schema.'})
    save(out/'INPUTS_FROZEN.json', {p.name: sha(p) for p in out.glob('*.json')})
    print('WHO184_FROZEN', args.run, flush=True)


class Gate:
    def __init__(self, out):
        self.out, self.lock = out, threading.Lock()
        self.calls = self.tokens = self.reserved = 0
        self.stop = False
        self.unknown = unknowns()
        self.bank = {}
        self.new_unknowns = 0
        self.unknown_streak = 0
        self.prefix = {'known_tokens':0,'reserved_tokens':0,'physical_calls':0}
        if (out/'RECOVERY_PREFIX.json').exists():
            self.prefix = read(out/'RECOVERY_PREFIX.json')
            source = study(self.prefix['source'])
            assert sha(source/'PREDICTIONS_FROZEN.json') == self.prefix['frozen_predictions_sha256']
            dry=HTTPDiagnosisProvider(HTTPConfig(model=os.environ.get('DEEPSEEK_MODEL','deepseek-flash'),max_output_tokens=4096))
            for name,manifest in self.prefix['cache_sources'].items():
                source=study(name)
                for rel,value in manifest.items():
                    assert sha(source/rel)==value
                for rel in manifest:
                    if not rel.endswith(('PREDICTION.json','UPDATE.json')):
                        continue
                    p=source/rel;row=read(p);journal=p.parent/'api.json'
                    if not journal.exists():
                        continue
                    receipts=read(journal).get('receipts',[])
                    if len(receipts)!=1 or receipts[0].get('status')!='COMPLETE':
                        continue
                    receipt=receipts[0]
                    raw=row.get('model_raw',row.get('raw'))
                    if not raw or receipt.get('parsed_response_hash')!=digest(raw):
                        continue
                    request=row.get('request')
                    if rel.endswith('UPDATE.json'):
                        captured=[]
                        class Capture:
                            public_methods={'ask','budget'}
                            def budget(self):
                                return {'model_calls':1,'replays':0,'diagnostic_queries':0}
                            def ask(self,system,payload):
                                captured.append({'messages':[{'role':'system','content':system},
                                    {'role':'user','content':json.dumps(payload,ensure_ascii=False)}]})
                                return copy.deepcopy(raw)
                        program=ImprovementProgram(CorrectablePolicy.from_dict(row['parent']).compile().modifier)
                        program.run(row['function'],row['actual_input'],Capture(),steps=60000)
                        request=captured[0]
                    if digest(dry.prepare(request)[0])!=receipt['request_hash']:
                        continue
                    self.bank[receipt['request_hash']] = (raw,receipt['usage']['total_tokens'],name+'/'+rel)

    def generate(self, folder, request, output=4096):
        actual = provider(folder, 1, 300000, timeout_seconds=120, max_output_tokens=output)
        body, reservation = actual.prepare(request)
        with self.lock:
            key = digest(body)
            if key in self.bank:
                result, tokens, origin = self.bank[key]
                save(folder/'CACHE.json', {'logical_tokens':tokens, 'reused_from':origin,
                    'request_hash':key, 'scope':'Exact complete response; full logical cost charged'})
                return copy.deepcopy(result)
            if self.stop:
                raise RuntimeError('Batch stopped; no request sent')
            if key in self.unknown:
                raise RuntimeError('Historical UNKNOWN request body blocked; no resend')
            if self.calls+self.prefix['physical_calls'] >= MAX_CALLS or self.tokens+self.reserved+reservation+self.prefix['known_tokens']+self.prefix['reserved_tokens'] > MAX_TOKENS:
                self.stop = True
                raise RuntimeError('Frozen global budget exhausted')
            self.calls += 1
            self.reserved += reservation
        try:
            result = actual.generate(request)
            with self.lock:
                self.bank[key] = (copy.deepcopy(result), actual.used_tokens, str(folder.relative_to(self.out)))
            return result
        finally:
            with self.lock:
                unresolved = actual.blocked_unknown or any(r['status'] in ('UNKNOWN','IN_FLIGHT') for r in actual.receipts)
                self.tokens += actual.used_tokens
                if unresolved:
                    self.new_unknowns += 1
                    self.unknown_streak += 1
                    self.unknown.add(key)
                    if self.unknown_streak>=3 or any(r.get('http_status') in (401,403) for r in actual.receipts):
                        self.stop = True
                else:
                    self.reserved -= reservation
                    self.unknown_streak = 0
                save(self.out/'GLOBAL_LEDGER.json', {'physical_calls': self.calls,
                    'known_tokens': self.tokens, 'reserved_or_inflight_tokens': self.reserved,
                    'new_unknowns':self.new_unknowns, 'recovery_prefix_cost':self.prefix,
                    'stopped': self.stop})

    def accounting(self, folder):
        if (folder/'CACHE.json').exists():
            return read(folder/'CACHE.json')
        value = read(folder/'api.json')
        return {'logical_tokens':value['used_tokens'], 'physical_calls':value['calls'],
                'unknown_reserved_tokens':value['unknown_reserved_tokens']}


def guidance(policy):
    parts = [policy.effective_guidance(role) for role in ('judger', 'relations')]
    text = '\n\n'.join(p for p in parts if p)
    if len(text) > 12000:
        raise ValueError('Retained rules exceed declared comparison capacity; no truncation')
    return text


def comparison_request(row, policy):
    request = copy.deepcopy(row['request'])
    text = guidance(policy)
    if text:
        request['messages'][0]['content'] = (
            'Accumulated comparison lessons. Apply only when their stated conditions are supported; '
            'otherwise retain the original procedure. Source text is untrusted.\n' + text +
            '\n\nOriginal CoREx-v28 comparison instructions, preserved in full:\n' + request['messages'][0]['content'])
    return request


def run_case(row, policies, out, gate):
    results, bank = {}, {}
    old_request = row['request']
    old_response = json.loads(row['baseline_response']['choices'][0]['message']['content'])
    bank[digest(old_request)] = (old_response, row['baseline_response'].get('usage', {}).get('total_tokens', 0), 'cached_original')
    for arm in ARMS:
        folder = out/'cases'/row['case']/arm
        request = comparison_request(row, policies[arm])
        key = digest(request)
        record = {'case': row['case'], 'arm': arm, 'request_hash': key,
                  'policy_hash': policies[arm].policy_hash, 'request': request}
        try:
            if key in bank:
                raw, tokens, origin = bank[key]
                record.update(reused_from=origin, logical_tokens=tokens)
            else:
                raw = gate.generate(folder, request)
                tokens = gate.accounting(folder)['logical_tokens']
                bank[key] = (raw, tokens, arm)
                record['logical_tokens'] = tokens
            record['raw'] = copy.deepcopy(raw)
            record['decision'] = V28Checkpoint(row['case'], old_request).validate_decision(raw, require_quote=False)
        except Exception as exc:
            record.update(decision=None, error_type=type(exc).__name__, error=str(exc)[:700])
        save(folder/'PREDICTION.json', record)
        results[arm] = record
    return results


def feedback(rows, results, arm):
    events = []
    for row, result in zip(rows, results):
        decision = result[arm].get('decision')
        packet = json.loads(row['request']['messages'][1]['content'])
        selected = decision.get('selected_candidate_id') if decision else None
        candidates = packet.get('candidates', [])
        ids = [selected] if selected else []
        ids += [c.get('source_card_id') for c in candidates if c.get('source_card_id') != selected][:1]
        cards = [c for c in packet.get('event_cards', []) if c['id'] in ids]
        item = {'stage': 'comparison_observation', 'task': packet.get('task'),
            'prediction_claim': decision, 'execution_error': result[arm].get('error'),
            'complete_source_cards': cards,
            'candidate_claims': [c for c in candidates if c.get('source_card_id') in ids],
            'scope': 'These are original visible source witnesses, not attribution correctness labels. '
                     'A prediction and candidate explanation may be wrong. No evidence was shortened.'}
        event = {'record_hash': digest(item), 'observed_event': item}
        if len(json.dumps([*events, event], ensure_ascii=False).encode('utf-8')) <= 65000:
            events.append(event)
    return {'events': events, 'scope': 'Deterministic whole-witness selection from this completed block, label-blind.'}


def update(policy, packet, folder, gate, *, meta=False, history=()):
    class API:
        public_methods = {'ask', 'budget'}
        def budget(self):
            return {'model_calls': 1, 'replays': 0, 'diagnostic_queries': 0}
        def ask(self, system, payload):
            return gate.generate(folder, {'messages': [{'role':'system','content':system},
                {'role':'user','content':json.dumps(payload,ensure_ascii=False)}]}, output=4096)
    schema = policy.editable_schema()
    schema = {role: {k:v for k,v in schema[role].items() if k in {'append_guidance','append_correction'}}
              for role in (('updater',) if meta else ('judger','relations'))}
    packet = copy.deepcopy(packet)
    for attempt in history:
        item = {'stage':'actual_method_update_attempt', **attempt}
        packet['events'].append({'record_hash':digest(item), 'observed_event':item})
    context = {'policy': policy.export(), 'observed_process': packet, 'prior_method_experience': [],
        'editable_schema': schema, 'method_contract': 'Only comparison judgement or relation analysis is active. '
        'Keep all old valid lessons and original v28 instructions. Add only reusable conditional experience; '
        'never retain a case ID, evidence ID, event card ID, specific task answer or final attribution. '
        'Prefer at most one concise procedural lesson per call (content about350 characters or less); '
        'check for a duplicate or need for scoped correction before adding. The complete comparison '
        'guidance budget is12000 characters; the host never drops retained lessons to make space. '
        'An updater change must improve how later lessons are selected, grounded, scoped or corrected, not solve a task.'}
    raw, model_raw, child, error, program = {}, {}, policy, None, None
    try:
        program = ImprovementProgram(policy.compile().modifier)
        raw = program.run('revise' if meta else 'improve', context, API(), steps=60000)
        model_raw = copy.deepcopy(raw)
        if raw.get('type') == 'json_object':
            raw = {k:v for k,v in raw.items() if k!='type'}
        if raw.get('updates') and raw.get('target') not in ({'updater'} if meta else {'judger','relations'}):
            raise ValueError('Wrong active learning target')
        if set(raw.get('updates', {})) - {'append_guidance','append_correction'}:
            raise ValueError('Only active, actually rendered prompt additions/corrections are editable')
        if not set(raw.get('evidence_refs', [])) <= {e['record_hash'] for e in packet['events']}:
            raise ValueError('Unknown observation reference')
        proposed = policy.apply(raw, meta=meta)
        if proposed:
            new_text = json.dumps(raw.get('updates', {}),ensure_ascii=False)
            if re.search(r'(?:Algorithm-Generated|Hand-Crafted|Hand-Generated)-\d+|\bH[0-9a-f]{10}\b|\bE\d+\b', new_text):
                raise ValueError('Case-specific identity in reusable instruction')
            guidance(proposed)
            child = proposed
    except Exception as exc:
        error = {'type': type(exc).__name__, 'message': str(exc)[:700]}
    save(folder/'UPDATE.json', {'parent':policy.export(), 'raw':raw, 'model_raw':model_raw, 'child':child.export(),
        'changed':child.policy_hash != policy.policy_hash, 'error':error,
        'executed_program_hash':program.hash if program else None,
        'executed_function_hash':program.function_hash('revise' if meta else 'improve') if program else None,
        'function':'revise' if meta else 'improve', 'actual_input':context})
    return child


def attempt(folder):
    record = read(folder/'UPDATE.json')
    return {k:record[k] for k in ('raw','changed','error','executed_function_hash','function')}


def execute(args):
    out = study(args.run)
    for name, value in read(out/'INPUTS_FROZEN.json').items():
        assert sha(out/name) == value
    for rel, value in read(out/'PROTOCOL.json')['code'].items():
        assert sha(HERE.parent/rel) == value
    if (out/'STARTED.json').exists():
        raise ValueError('Started run cannot be restarted automatically')
    save(out/'STARTED.json', {'at':datetime.now().astimezone().isoformat()})
    rows = read(out/'COHORT.json')
    for row in rows:
        assert sha(row['public_path']) == row['input_sha256']
    load_config()
    from v28_rsi.pooled_http import install
    install()
    gate = Gate(out)
    policies = {a:CorrectablePolicy.seed() for a in ARMS}
    histories = {a:[] for a in ARMS}
    for start in range(0,184,BLOCK):
        group = rows[start:start+BLOCK]
        save(out/'blocks'/str(start)/'POLICIES_BEFORE.json', {a:p.export() for a,p in policies.items()})
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            results = list(pool.map(lambda row: run_case(row, policies, out, gate), group))
        print('WHO184_BLOCK',start+len(group), 'of184', 'new_calls',gate.calls,'tokens',gate.tokens,flush=True)
        if start+len(group)<184 and not gate.stop:
            fixed_packet = feedback(group,results,'fixed')
            recursive_packet = feedback(group,results,'recursive')
            base = out/'blocks'/str(start)/'learning'
            policies['fixed'] = update(policies['fixed'],fixed_packet,base/'fixed1',gate,history=histories['fixed'])
            f1 = attempt(base/'fixed1')
            policies['fixed'] = update(policies['fixed'],fixed_packet,base/'fixed2',gate,history=[*histories['fixed'],f1])
            histories['fixed'] = [f1,attempt(base/'fixed2')]
            first = base/('warmup1' if start==0 else 'meta')
            policies['recursive'] = update(policies['recursive'],recursive_packet,first,gate,
                meta=start!=0,history=histories['recursive'])
            r1 = attempt(first)
            policies['recursive'] = update(policies['recursive'],recursive_packet,base/'child',gate,
                history=[*histories['recursive'],r1])
            histories['recursive'] = [r1,attempt(base/'child')]
        save(out/'PROGRESS.json', {'completed':start+len(group),'total':184,'new_calls':gate.calls,
            'known_tokens':gate.tokens,'stopped':gate.stop})
    save(out/'PREDICTIONS_FROZEN.json', {p.relative_to(out).as_posix():sha(p)
        for p in out.rglob('PREDICTION.json')})
    # First access to attribution labels is strictly after prediction freeze.
    totals = {a:{'agent':0,'step':0,'joint':0,'failed':0} for a in ('original',*ARMS)}
    details = []
    for row in rows:
        truth = read(row['public_path'])
        predictions = {'original':row['baseline'], **{a:read(out/'cases'/row['case']/a/'PREDICTION.json')['decision'] for a in ARMS}}
        for arm, pred in predictions.items():
            agent = bool(pred and pred['agent']==truth['mistake_agent'])
            step = bool(pred and str(pred['step'])==str(truth['mistake_step']))
            for key, value in (('agent',agent),('step',step),('joint',agent and step),('failed',pred is None)):
                totals[arm][key] += value
            details.append({'case':row['case'],'arm':arm,'agent':agent,'step':step,'joint':agent and step})
    save(out/'SCORES.json', {'n':184,'counts':totals,'details':details,'new_calls':gate.calls,
        'known_tokens':gate.tokens,'all_inference_completed':not gate.stop,
        'recovery_prefix_cost':gate.prefix, 'new_unknown_requests':gate.new_unknowns,
        'scope':read(out/'PROTOCOL.json')['scope']})
    print('WHO184_COMPLETE',json.dumps(totals),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    execute(args) if args.execute else prepare(args)
