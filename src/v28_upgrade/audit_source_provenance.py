"""Read-only source/anchor audit, independent of model calls and gold scoring.

The validator never repairs a quote, card, event, or output. CLI reports are
written beside this script, outside every frozen source study.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PureWindowsPath
import re


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / 'SOURCE_PROVENANCE_AUDIT.json'


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def member(root, relative):
    if (not isinstance(relative, str) or not relative or PureWindowsPath(relative).drive
            or PureWindowsPath(relative).is_absolute() or Path(relative).is_absolute()):
        raise ValueError('Expected a relative path inside the declared source root')
    path = (root / relative.replace('\\', '/')).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Path leaves the declared source root')
    return path


def normalize_name(value):
    # This is the original corex_anchor_v2 source-name normalization. A card's
    # proposed responsible agent may differ from its recorded public speaker.
    return re.sub(r'\s*\([^)]*\)\s*$', '', str(value or '')).strip()


def validate_source(row, srcdir, source_root, public, metadata):
    """Return structured failures without loading attribution labels or APIs.

    Missing row raw/public hashes fail closed as ``not_recorded``. An optional
    study-level cohort pin or legacy anchor-status flag may be unrecorded: they
    are reported honestly, never replaced with a computed "expected" hash.
    The legacy prediction itself MUST have a valid frozen-manifest hash.
    """
    result = {'case_id': row.get('case_id'), 'dataset': row.get('dataset'),
              'issues': [], 'checks': {}, 'fingerprints': {}, 'retained_decision': None,
              'immutable_source_chain_valid': False, 'source_anchor_valid': False,
              'ready_for_inference': False}

    def check(name, status, message='', *, domain='chain', blocking=True, expected=None, actual=None):
        entry = {'status': status, 'blocking': blocking, 'domain': domain}
        if expected is not None:
            entry['expected'] = expected
        if actual is not None:
            entry['actual'] = actual
        result['checks'][name] = entry
        if status != 'valid':
            result['issues'].append({'code': name, 'severity': 'not_recorded' if status == 'not_recorded'
                                     else ('fatal' if domain == 'chain' and blocking else 'error'),
                                     'domain': domain, 'blocking': blocking, 'message': message})
        return status == 'valid'

    def finish():
        result['immutable_source_chain_valid'] = not any(
            issue['domain'] == 'chain' and issue['blocking'] for issue in result['issues'])
        result['source_anchor_valid'] = (result['checks'].get('strict_retained_decision', {}).get('status') == 'valid'
                                         and result['checks'].get('legacy_source_anchor_flag', {}).get('status') != 'invalid')
        result['ready_for_inference'] = result['immutable_source_chain_valid'] and result['source_anchor_valid']
        return result

    def read_object(path, name):
        try:
            value = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(value, dict):
                raise ValueError('Expected a JSON object')
            result['fingerprints'][name + '_file_sha256'] = sha(path)
            return value
        except (OSError, ValueError, TypeError):
            check(name, 'invalid', 'Required source artifact is missing or invalid JSON')
            return None

    try:
        root, folder = Path(source_root).resolve(), Path(srcdir).resolve()
        dataset, case_id = row.get('dataset'), row.get('case_id')
        if (dataset not in {'who', 'pro', 'trail'} or not isinstance(case_id, str)
                or not case_id or case_id in {'.', '..'} or any(c in case_id for c in '/\\:')):
            raise ValueError('Invalid attribution dataset/case path')
        expected_folder = member(root, dataset + '/' + case_id)
        if folder != expected_folder:
            raise ValueError('Source case directory must exactly match source_root/dataset/case_id')
        check('case_path', 'valid')
    except (OSError, ValueError, TypeError):
        check('case_path', 'invalid', 'Source case path is outside its exact declared cohort location')
        return finish()

    cohort = read_object(root / 'cohort.json', 'source_cohort')
    if cohort is None:
        return finish()
    matches = [item for item in cohort.get('rows', []) if isinstance(item, dict)
               and (item.get('dataset'), item.get('case_id')) == (dataset, case_id)]
    if not check('cohort_row_identity', 'valid' if len(matches) == 1 else 'invalid',
                 'The source cohort must contain exactly one row with this dataset/case ID'):
        return finish()
    frozen_row = matches[0]
    manifest_path = next((root / name for name in ('PREDICTIONS_FROZEN.json', 'SNAPSHOTS_FROZEN.json')
                          if (root / name).is_file()), root / 'PREDICTIONS_FROZEN.json')
    manifest = read_object(manifest_path, 'frozen_manifest')
    if manifest is None:
        return finish()
    normalized = {}
    paths_valid = True
    for relative, expected in manifest.items():
        try:
            path = member(root, relative)
            if not isinstance(expected, str) or not re.fullmatch(r'[0-9a-f]{64}', expected):
                raise ValueError('Invalid frozen hash')
            if path in normalized and normalized[path] != expected:
                raise ValueError('Conflicting hashes for the same frozen path')
            normalized[path] = expected
        except (OSError, ValueError, TypeError):
            paths_valid = False
    check('frozen_manifest_paths', 'valid' if paths_valid else 'invalid',
          'Frozen artifact paths/hashes must be valid members of the source study')
    if not paths_valid:
        return finish()
    cohort_pin = normalized.get((root / 'cohort.json').resolve())
    check('cohort_file_frozen_hash', 'not_recorded' if cohort_pin is None else
          ('valid' if sha(root / 'cohort.json') == cohort_pin else 'invalid'),
          'This source manifest did not record a separate cohort-file hash', blocking=cohort_pin is not None,
          expected=cohort_pin, actual=sha(root / 'cohort.json'))

    for field in ('source_sha256', 'public_sha256'):
        expected = frozen_row.get(field)
        if field in row:
            check('input_row_' + field, 'valid' if row[field] == expected else 'invalid',
                  'The caller row hash differs from the original source cohort', expected=expected, actual=row[field])
        else:
            check('input_row_' + field, 'not_recorded', 'The caller row did not record this hash', blocking=False)
    try:
        raw_path = Path(frozen_row['path']).resolve()
        path_matches = Path(row['path']).resolve() == raw_path
    except (OSError, KeyError, TypeError, ValueError):
        path_matches = False
    if check('raw_source_path', 'valid' if path_matches else 'invalid',
             'The raw source path must equal the path explicitly recorded by the original cohort'):
        expected = frozen_row.get('source_sha256')
        try:
            actual = sha(raw_path)
            result['fingerprints']['raw_source_sha256'] = actual
        except OSError:
            actual = None
        check('raw_source_hash', 'not_recorded' if expected is None else ('valid' if actual == expected else 'invalid'),
              'A matching recorded raw-file hash is required', expected=expected, actual=actual)

    expected_public = frozen_row.get('public_sha256')
    try:
        actual_public = digest(public)
        history = public['history']
        if (not isinstance(history, list) or not history or any(not isinstance(event, dict)
                or not isinstance(event.get('content'), str) for event in history)):
            raise ValueError('Invalid public history')
        result['fingerprints']['current_public_sha256'] = actual_public
        check('current_public_hash', 'not_recorded' if expected_public is None else
              ('valid' if actual_public == expected_public else 'invalid'),
              'Current public input must match the original cohort hash', expected=expected_public, actual=actual_public)
    except (KeyError, ValueError, TypeError):
        history = []
        check('current_public_hash', 'invalid', 'Current sanitized public history is malformed')
    stored_public = read_object(folder / 'public.json', 'stored_public')
    if stored_public is not None:
        actual = digest(stored_public)
        check('stored_public_hash', 'not_recorded' if expected_public is None else
              ('valid' if actual == expected_public else 'invalid'),
              'Stored public input must match the original cohort hash', expected=expected_public, actual=actual)
        check('public_history_identity', 'valid' if stored_public.get('history') == history else 'invalid',
              'Old and current public history must have identical ordered names and contents')
    stored_metadata = read_object(folder / 'metadata.json', 'stored_metadata')
    if stored_metadata is not None:
        try:
            # JSON normalizes integer step keys into strings without renumbering.
            normalized_metadata = json.loads(json.dumps(metadata, ensure_ascii=False, allow_nan=False))
            check('metadata_identity', 'valid' if stored_metadata == normalized_metadata else 'invalid',
                  'Current metadata must equal the original public-source metadata')
            if dataset == 'trail':
                span_ids = normalized_metadata.get('span_ids')
                valid_map = (isinstance(span_ids, dict) and set(span_ids) == {str(i) for i in range(len(history))}
                             and all(isinstance(value, str) and bool(value) for value in span_ids.values())
                             and len(set(span_ids.values())) == len(span_ids))
                check('native_span_map', 'valid' if valid_map else 'invalid',
                      'Each original public step must map to exactly one unique recorded native span ID')
                if isinstance(span_ids, dict):
                    result['fingerprints']['native_span_map_sha256'] = digest(span_ids)
        except (ValueError, TypeError, AttributeError):
            check('metadata_identity', 'invalid', 'Current public metadata is malformed')

    legacy_path = (folder / 'legacy.json').resolve()
    frozen_legacy_hash = normalized.get(legacy_path)
    if frozen_legacy_hash is None:
        check('frozen_legacy_hash', 'not_recorded', 'Required legacy prediction is not in a frozen manifest')
        # Missing a mandatory frozen legacy is a fatal source-chain failure.
        result['issues'][-1]['severity'] = 'fatal'
        return finish()
    try:
        actual_legacy_hash = sha(legacy_path)
    except OSError:
        actual_legacy_hash = None
    if not check('frozen_legacy_hash', 'valid' if actual_legacy_hash == frozen_legacy_hash else 'invalid',
                 'Legacy prediction must exactly match its frozen hash', expected=frozen_legacy_hash, actual=actual_legacy_hash):
        return finish()
    legacy = read_object(legacy_path, 'legacy')
    checkpoint = read_object(folder / 'checkpoint.json', 'checkpoint')
    if legacy is None or checkpoint is None:
        return finish()
    result['retained_decision'] = copy.deepcopy(legacy.get('decision'))
    records = legacy.get('records', [])
    if not isinstance(records, list):
        check('frozen_original_comparison', 'invalid', 'Frozen legacy comparison records are malformed')
        return finish()
    comparisons = [entry for entry in records if isinstance(entry, dict)
                   and entry.get('stage') == 'original_v28_comparison' and isinstance(entry.get('request'), dict)]
    if not check('frozen_original_comparison', 'valid' if comparisons else 'invalid',
                 'A required original comparison request is missing from the frozen legacy record'):
        return finish()
    comparison = comparisons[0]
    check('checkpoint_frozen_request_identity', 'valid' if checkpoint == comparison['request'] else 'invalid',
          'Checkpoint must equal the original request preserved inside the frozen legacy prediction')
    check('retained_decision_identity', 'valid' if legacy.get('decision') == comparison.get('response') else 'invalid',
          'Retained legacy decision must not be remapped or rewritten after comparison')
    try:
        payload = json.loads(checkpoint['messages'][1]['content'])
        cards = payload['event_cards']
        if not isinstance(cards, list) or not cards or not all(isinstance(card, dict) for card in cards):
            raise ValueError('Missing cards')
    except (ValueError, KeyError, TypeError, IndexError):
        check('checkpoint_payload', 'invalid', 'Original checkpoint has no valid event-card payload')
        return finish()
    card_ids = [card.get('id') for card in cards]
    unique_ids = all(isinstance(value, str) and bool(value) for value in card_ids) and len(set(card_ids)) == len(cards)
    check('original_card_ids_unique', 'valid' if unique_ids else 'invalid',
          'Original event-card IDs must be unique')
    for ordinal, card in enumerate(cards):
        prefix = 'card_' + str(ordinal)
        step = card.get('step')
        if not check(prefix + '_step', 'valid' if type(step) is int and 0 <= step < len(history) else 'invalid',
                     'Original card step is outside the unchanged public history'):
            continue
        event = history[step]
        speaker = normalize_name(event.get('name') or event.get('role') or 'unknown')
        proposed = card.get('agent')
        expected_id = ('H' + hashlib.sha256((proposed.casefold() + '\0' + str(step)).encode('utf-8')).hexdigest()[:10]
                       if isinstance(proposed, str) else None)
        check(prefix + '_id', 'valid' if expected_id is not None and card.get('id') == expected_id else 'invalid',
              'Card ID must retain the original proposed-agent/step identity')
        check(prefix + '_recorded_speaker', 'valid' if card.get('recorded_speaker') == speaker else 'invalid',
              'Recorded speaker must match the original normalized public name; proposed responsibility may differ')
        check(prefix + '_source_length', 'valid' if card.get('source_total_chars') == len(event['content']) else 'invalid',
              'Original full source length differs from the immutable public event')
        windows = card.get('source_windows')
        valid_windows = isinstance(windows, list) and bool(windows)
        if valid_windows:
            for window in windows:
                if not isinstance(window, dict):
                    valid_windows = False
                    break
                offset, content = window.get('offset'), window.get('content')
                valid_windows = valid_windows and (type(offset) is int and offset >= 0 and isinstance(content, str)
                                and bool(content) and event['content'][offset:offset + len(content)] == content)
        check(prefix + '_source_windows', 'valid' if valid_windows else 'invalid',
              'Every source window must equal the unchanged original step at its recorded offset')
    for kind in ('evidence', 'source_observations'):
        excerpts = payload.get(kind, [])
        if not isinstance(excerpts, list):
            check(kind + '_schema', 'invalid', 'Original source excerpts must be a list')
            continue
        ids = [entry.get('id') for entry in excerpts if isinstance(entry, dict) and entry.get('id') is not None]
        valid_ids = all(isinstance(value, str) and bool(value) for value in ids) and len(ids) == len(set(ids))
        if kind == 'evidence' and len(ids) != len(excerpts):
            check(kind + '_ids_recorded', 'not_recorded', 'Every native evidence entry requires its original ID')
        check(kind + '_ids_unique', 'valid' if valid_ids else 'invalid',
              'Source excerpt IDs must not collide within their original catalogue')
        for ordinal, excerpt in enumerate(excerpts):
            name = kind + '_' + str(ordinal)
            if not isinstance(excerpt, dict):
                check(name, 'invalid', 'Original source excerpt is malformed')
                continue
            step, offset, content = excerpt.get('step'), excerpt.get('offset'), excerpt.get('content')
            valid_step = type(step) is int and 0 <= step < len(history)
            valid = (valid_step and type(offset) is int and offset >= 0 and isinstance(content, str) and bool(content)
                     and history[step]['content'][offset:offset + len(content)] == content)
            check(name + '_source', 'not_recorded' if offset is None else ('valid' if valid else 'invalid'),
                  'Native evidence step, offset and content must match one original source slice')
            if valid_step and 'public_speaker' in excerpt:
                speaker = normalize_name(history[step].get('name') or history[step].get('role') or 'unknown')
                check(name + '_speaker', 'valid' if normalize_name(excerpt['public_speaker']) == speaker else 'invalid',
                      'Recorded excerpt speaker differs from its original source')

    flag = legacy.get('source_anchor_valid')
    if flag is None:
        check('legacy_source_anchor_flag', 'not_recorded', 'No explicit historical anchor-validity flag was recorded',
              domain='anchor', blocking=False)
    else:
        check('legacy_source_anchor_flag', 'valid' if flag is True else 'invalid',
              'Historical legacy output explicitly failed its source-anchor audit', domain='anchor', actual=flag)
    try:
        from v28_rsi.core import V28Checkpoint
        state = V28Checkpoint(case_id, checkpoint)
    except (ValueError, KeyError, TypeError, IndexError, RuntimeError):
        check('checkpoint_core_contract', 'invalid', 'Checkpoint is incompatible with the protected original v28 core')
        return finish()
    try:
        state.validate_decision(result['retained_decision'])
        check('strict_retained_decision', 'valid', domain='anchor')
    except (ValueError, KeyError, TypeError, IndexError):
        check('strict_retained_decision', 'invalid',
              'Retained decision has no exact valid quote in its selected original card; no alias/remapping was attempted',
              domain='anchor')
    return finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, help='Frozen attribution source study name')
    parser.add_argument('--rows-study', '--run', dest='rows_study', help='Study selecting rows; its files stay unchanged')
    parser.add_argument('--all-trail', action='store_true', help='Also audit every original TRAIL row')
    args = parser.parse_args()
    studies = HERE / 'studies'
    source = member(studies, args.source)
    if source.parent != studies.resolve():
        raise ValueError('Source must be one direct study name')
    cohort = json.loads((source / 'cohort.json').read_text(encoding='utf-8'))
    if args.rows_study:
        selector = member(studies, args.rows_study)
        if selector.parent != studies.resolve():
            raise ValueError('Row selector must be one direct study name')
        rows = json.loads((selector / 'cohort.json').read_text(encoding='utf-8'))['rows']
    else:
        rows = cohort['rows']
    if args.all_trail:
        selected = {(row['dataset'], row['case_id']) for row in rows}
        rows = [*rows, *(row for row in cohort['rows'] if row['dataset'] == 'trail'
                        and (row['dataset'], row['case_id']) not in selected)]
    from v28_rsi.benchmarks import load_public
    results = []
    for row in rows:
        try:
            originals = [item for item in cohort['rows']
                         if (item.get('dataset'), item.get('case_id')) == (row.get('dataset'), row.get('case_id'))]
            if len(originals) != 1:
                raise ValueError('Row is absent from the original source cohort')
            # Load only the original source's declared raw path. A modified
            # selector row cannot redirect even an offline audit to other data.
            public, metadata = load_public(originals[0])  # Public adapters only; never score_frozen().
        except (OSError, ValueError, TypeError, KeyError):
            public, metadata = {}, {}
        results.append(validate_source(row, source / row['dataset'] / row['case_id'], source, public, metadata))
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'audit_code_sha256': sha(Path(__file__)),
              'source': source.name, 'rows_study': args.rows_study, 'selected_denominator': len(rows), 'rows': results,
              'summary': {'immutable_source_chain_valid': sum(row['immutable_source_chain_valid'] for row in results),
                          'source_anchor_valid': sum(row['source_anchor_valid'] for row in results),
                          'ready_for_inference': sum(row['ready_for_inference'] for row in results)},
              'scope': 'Independent read-only provenance audit. Original predictions, card windows, step/span mappings and frozen scores are unchanged. Failures remain in the denominator. No model API or attribution labels are accessed.'}
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print('SOURCE_PROVENANCE_AUDIT', json.dumps(report['summary']), 'denominator', len(rows))


if __name__ == '__main__':
    main()
