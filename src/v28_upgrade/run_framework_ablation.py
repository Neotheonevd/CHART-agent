"""Run the v28 attribution framework and ablations against sealed development tapes."""
import argparse
from collections import Counter
from pathlib import Path
import json
import socket
from unittest.mock import patch

from draft_rsi import relation_experiment as runtime
from run_capability_pilot import read, sha
from v28_rsi.additive_io import durable_save as save
from v28_rsi.benchmarks import who_public
from v28_rsi.core import digest

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / 'studies/argus_reader_handoff_formal32_13f2488b010a4a67'
CHAMPION = HERE / 'WHO184_FROZEN_CHAMPION.json'
ARMS = {
    'full': dict(contrast=True, planner=True, components=True),
    'contrast_off': dict(contrast=False, planner=True, components=True),
    'planner_experience_off': dict(contrast=True, planner=False, components=True),
    'component_experience_off': dict(contrast=True, planner=True, components=False),
    'no_rsi': dict(contrast=True, planner=False, components=False),
}


class RecordedResponses:
    """Replay evidence judgments only on the exact predicates and source receipts."""

    def __init__(self, tape, incumbent):
        self.tape = tape
        self.incumbent = incumbent
        self.calls = Counter()
        self.matched = Counter()

    def recorded_entailment(self, previous, payload, reply):
        predicates = ('incumbent_prediction', 'alternative_prediction', 'search_term')
        if any(previous.get(key) != payload.get(key) for key in predicates):
            return {}
        old_quotes = previous.get('observed_quotes')
        if not isinstance(old_quotes, list) or not isinstance(reply, dict):
            return {}
        bindings = {}
        for old in old_quotes:
            matches = [quote['id'] for quote in payload['observed_quotes'] if quote['quote'] == old['quote']]
            if len(matches) != 1:
                return {}
            bindings[old['id']] = matches[0]
        report = {}
        for side in ('incumbent', 'alternative'):
            item = reply.get(side, {})
            ids = item.get('locators', [])
            if any(handle not in bindings for handle in ids):
                return {}
            report[side] = dict(item, locators=[bindings[handle] for handle in ids])
        if bindings:
            self.matched['judge_rebound'] += 1
        return report

    def generate(self, folder, request, output=4096):
        stage = folder.name
        self.calls[stage] += 1
        if self.calls.total() > 3:
            raise RuntimeError('Per-arm response budget exceeded')
        payload = json.loads(request['messages'][1]['content'])
        record = self.tape.get(stage)
        if record:
            previous, reply = record
            if stage == 'before':
                # The old explanation text is held fixed with the recorded proposal.
                # Only reuse it for the same attribution location and public excerpts.
                old_location = tuple(previous.get('incumbent', {}).get(key) for key in ('agent', 'step'))
                new_location = tuple(payload['incumbent'].get(key) for key in ('agent', 'step'))
                if old_location != new_location:
                    return {'dispute': None, 'alternative_step': None}
                keys = ('task', 'reference_task_answer', 'original_events', 'source_handle_contract', 'step_catalog')
            elif stage == 'after':
                keys = ('predeclared_dispute', 'actual_reads', 'independent_evidence', 'comparison_context')
            else:
                keys = tuple(payload)
            if all(previous.get(key) == payload.get(key) for key in keys):
                self.matched[stage] += 1
                return reply
            if stage == 'judge':
                return self.recorded_entailment(previous, payload, reply)
        if stage == 'before':
            return {'dispute': None, 'alternative_step': None}
        if stage == 'judge':
            return {}
        if stage == 'after':
            return {'verdict': 'inconclusive', 'decision': self.incumbent}
        if stage == 'v28':
            return self.incumbent
        raise ValueError(f'Unknown stage: {stage}')


def load_tape(folder):
    tape, pins = {}, {}
    for stage, relative in (('before', 'before'), ('judge', 'entailment/judge'),
                            ('after', 'after'), ('v28', 'v28')):
        request, reply = (folder / relative / name for name in ('REQUEST.json', 'RESULT.json'))
        if request.is_file() and reply.is_file():
            tape[stage] = (json.loads(read(request)['messages'][1]['content']), read(reply))
            for path in (request, reply):
                pins[path.relative_to(ARCHIVE).as_posix()] = sha(path)
    return tape, pins


def run(out):
    protocol = read(ARCHIVE / 'PAIRED_PROTOCOL.json')
    champion = read(CHAMPION)['stronger_historical_v28_reference']
    rows = [{**row, 'incumbent': champion['decisions'][row['case']]} for row in protocol['cases']]
    assert len(rows) == 32 and len({row['case'] for row in rows}) == 32
    tapes, pins = {}, {}
    for row in rows:
        case = row['case']
        assert sha(row['source_path']) == row['source_sha256']
        tapes[case], hashes = load_tape(ARCHIVE / 'experiments/candidate' / digest(case)[:16])
        pins.update(hashes)
    out.mkdir(parents=True)
    code = [Path(__file__), HERE / 'draft_rsi/framework.py', HERE / 'draft_rsi/relation_experiment.py',
            HERE / 'draft_rsi/probe_skill.py', HERE / 'draft_rsi/source_actions.py',
            HERE / 'draft_rsi/relation_revision.py', HERE / 'draft_rsi/reader_relation.py']
    snapshot = out / 'code_snapshot'
    for path in code:
        dest = snapshot / path.relative_to(HERE)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(path.read_bytes())
    public_paths = []
    for index, row in enumerate(rows):
        public = who_public(row['source_path'])
        path = out / 'public' / f'{index}.json'
        save(path, {'question': public['question'], 'ground_truth': public['reference_task_answer'],
                    'history': public['history']})
        public_paths.append(path)
    save(out / 'PROTOCOL.json', {'arms': ARMS, 'source': ARCHIVE.name,
        'cohort': {row['case']: row['source_sha256'] for row in rows},
        'historical_protocol_sha256': sha(ARCHIVE / 'PAIRED_PROTOCOL.json'),
        'champion_sha256': sha(CHAMPION), 'recorded_io': pins,
        'public_inputs': {path.relative_to(out).as_posix(): sha(path) for path in public_paths},
        'code': {path.relative_to(HERE).as_posix(): sha(path) for path in code},
        'scope': ('Historical development32. Offline conditional replay. Freeze recorded proposals at '
                  'matching incumbent location and original source. Unmatched judgments abstain.'),
        'limits_per_case_arm': {'response_slots': 3, 'read_slots': 2}, 'new_api_calls': 0})
    predictions, states = {}, {}
    with patch.object(socket.socket, 'connect', side_effect=AssertionError('offline')), \
         patch.object(socket.socket, 'connect_ex', side_effect=AssertionError('offline')):
        for arm, switches in ARMS.items():
            seed = protocol['skill']
            runtime.configure_trial('evolving', {'skill': seed, 'framework': switches,
                'probe_evidence': True, 'schedule_reads': True})
            predictions[arm] = []
            for index, (row, public) in enumerate(zip(rows, public_paths, strict=True)):
                provider = RecordedResponses(tapes[row['case']], row['incumbent'])
                result = runtime.run_case(out / arm / str(index), provider,
                                          dict(row, source_path=public), seed, judge='always')
                if provider.calls.total() > 3 or result.get('dispatch', {}).get('attempted_reads', 0) > 2:
                    raise RuntimeError('Unmatched case budget')
                predictions[arm].append(dict(result, response_slots=dict(provider.calls),
                                             matched_tape=dict(provider.matched)))
            states[arm] = runtime.trial_state()
            print(arm, len(predictions[arm]), flush=True)
    runtime.configure_trial('fixed', {'skill': protocol['skill'], 'update_after': []})
    predictions['champion'] = [{'decision': row['incumbent']} for row in rows]
    save(out / 'PREDICTIONS.json', predictions)
    save(out / 'LINEAGE.json', states)
    save(out / 'FROZEN.json', {name: sha(out / name) for name in ('PROTOCOL.json', 'PREDICTIONS.json', 'LINEAGE.json')})
    return score(out, rows)


def score(out, rows):
    for name, expected in read(out / 'FROZEN.json').items():
        if sha(out / name) != expected:
            raise ValueError(f'Artifact differs from its freeze: {name}')
    predictions = read(out / 'PREDICTIONS.json')
    states = read(out / 'LINEAGE.json')
    truth = [read(row['source_path']) for row in rows]
    report = {}
    full = None
    for arm, decisions in predictions.items():
        correctness = {key: [] for key in ('agent', 'step', 'joint')}
        for decision, label in zip(decisions, truth, strict=True):
            chosen = decision['decision']
            agent = chosen['agent'] == label['mistake_agent']
            step = str(chosen['step']) == str(label['mistake_step'])
            for key, value in zip(correctness, (agent, step, agent and step), strict=True):
                correctness[key].append(value)
        if arm == 'full':
            full = correctness
        metrics = {}
        for key, values in correctness.items():
            comparisons = list(zip(full[key], values, strict=True))
            metrics[key] = {'correct': sum(values), 'full_wins': comparisons.count((True, False)),
                            'full_losses': comparisons.count((False, True)),
                            'ties': comparisons.count((False, False)) + comparisons.count((True, True))}
        state = states.get(arm, {})
        children = {entry['activated_hash'] for entry in state.get('drafts', []) if entry.get('activated')}
        report[arm] = {'metrics': metrics,
            'read_slots': sum(d.get('dispatch', {}).get('attempted_reads', 0) for d in decisions),
            'response_slots': sum(sum(d.get('response_slots', {}).values()) for d in decisions),
            'matched_recorded_stages': dict(sum((Counter(d.get('matched_tape', {})) for d in decisions), Counter())),
            'case_errors': sum(bool(d.get('errors')) for d in decisions),
            'skill_updates': len(children),
            'later_cases_executing_new_action': sum(receipt['updated_action_executed']
                                                   for receipt in state.get('execution', [])),
            'planner_reorders': sum(receipt['planner_reordered'] for receipt in state.get('execution', [])),
            'separating_reports': sum(receipt['independent_separation'] for receipt in state.get('execution', []))}
    result = {'n': len(rows), 'new_api_calls': 0, 'arms': report}
    save(out / 'RESULTS.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    print(json.dumps(run(parser.parse_args().output), ensure_ascii=False, indent=2))
