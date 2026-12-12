"""Verify held-out predictions and make comparative, subgroup and alarm-event tables."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime
from itertools import groupby
from pathlib import Path


SEED = 20261130
MODEL_NAMES = ('mfcc_svm', 'mfcc_cnn', 'beats_linear', 'beats_lora')
VARIANTS = 'ABCD'
SPLITS = ('validation', 'test')
RICE = 'Rice'
THRESHOLD = 0.5
CLIP_SECONDS = 10


def read_results(path, expected):
    seen = set()
    with path.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        identity = row['clip_id']
        reference = expected[identity]
        fields = ('split', 'date', 'parent', 'timestamp', 'source_frame', 'material', 'target', 'label', 'label_evidence')
        if identity in seen or any(str(reference[name] if reference[name] is not None else '') != row[name] for name in fields):
            raise ValueError(f'Unexpected row identity or metadata for {identity} in {path}')
        seen.add(identity)
        row['label'] = int(row['label'])
        row['score'] = float(row['score'])
        if not math.isfinite(row['score']) or not 0 <= row['score'] <= 1:
            raise ValueError(f'Invalid score for {identity} in {path}')
    if seen != set(expected):
        raise ValueError(f'Incomplete prediction table for {path}: {len(seen)} clips; expected {len(expected)}')
    return rows


def average_precision(rows):
    positives = sum(row['label'] for row in rows)
    if not positives or positives == len(rows):
        return None
    weighted = found = count = 0
    for _, group in groupby(sorted(rows, key=lambda row: -row['score']), key=lambda row: row['score']):
        ties = list(group)
        correct = sum(row['label'] for row in ties)
        found += correct
        count += len(ties)
        weighted += correct * found / count
    return weighted / positives


def detection(rows, threshold=THRESHOLD):
    positive = sum(row['label'] for row in rows)
    negative = len(rows) - positive
    tp = sum(row['score'] >= threshold for row in rows if row['label'])
    fp = sum(row['score'] >= threshold for row in rows if not row['label'])
    return {'positive': positive, 'tp': tp, 'recall': tp / positive if positive else None, 'negative': negative,
            'fp': fp, 'fpr': fp / negative if negative else None}


def comparison_row(identity, rows):
    rice = detection([row for row in rows if row['material'] == RICE])
    other = detection([row for row in rows if row['material'] != RICE])
    overall = detection(rows)
    both = overall['positive'] and overall['negative']
    alarms = overall['tp'] + overall['fp']
    return {**identity, 'n': len(rows), **{f'rice_{k}': v for k, v in rice.items()},
            **{f'other_{k}': v for k, v in other.items()},
            'all_accuracy': (overall['tp'] + overall['negative'] - overall['fp']) / len(rows) if both else None,
            'all_precision': overall['tp'] / alarms if both and alarms else None, 'all_recall': overall['recall'],
            'all_fpr': overall['fpr'], 'average_precision': average_precision(rows)}


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'Expected rows for {path}')
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def alarm_events(rows):
    """An alarm continues only across adjacent alerted windows in one negative parent recording."""
    by_parent = defaultdict(list)
    for row in rows:
        if not row['label']:
            by_parent[row['date'], row['material'], row['parent']].append(row)
    for (day, material, parent), clip_rows in sorted(by_parent.items()):
        ordered = sorted(clip_rows, key=lambda row: row['timestamp'])
        last_trigger = None
        alarms = 0
        for row in ordered:
            if row['score'] < THRESHOLD:
                last_trigger = None
                continue
            timestamp = datetime.fromisoformat(row['timestamp'])
            if last_trigger is None or abs((timestamp - last_trigger).total_seconds() - CLIP_SECONDS) > 0.001:
                alarms += 1
            last_trigger = timestamp
        stats = detection(ordered)
        seconds = len(ordered) * CLIP_SECONDS
        yield {'date': day, 'material': material, 'parent': parent, 'negative_windows': len(ordered),
               'false_positive_windows': stats['fp'], 'effective_listening_seconds': seconds,
               'false_alarm_events': alarms, 'false_alarm_events_per_listened_hour': 3600 * alarms / seconds}


def load_archived(round2, variant, expected):
    output = []
    for split in SPLITS:
        path = round2 / 'four_group_results' / variant / f'{split}_predictions.csv'
        group = {clip_id: row for clip_id, row in expected.items() if row['split'] == split}
        output.extend(read_results(path, group))
    return output


def review_windows(predictions):
    """Align D LoRA runs on the same test clips, retaining any disagreement with the weak label."""
    runs = {seed: {r['clip_id']: r['score'] for r in data if r['split'] == 'test'}
            for (model, variant, seed), data in sorted(predictions.items())
            if (model, variant) == ('beats_lora', 'D')}
    rows = []
    for row in predictions['beats_lora', 'D', SEED]:
        if row['split'] != 'test':
            continue
        scores = {f'score_{seed}': values[row['clip_id']] for seed, values in runs.items()}
        positive = sum(score >= THRESHOLD for score in scores.values())
        mismatches = len(runs) - positive if row['label'] else positive
        if mismatches:
            fields = ('clip_id', 'timestamp', 'parent', 'source_frame', 'material', 'target', 'label', 'label_evidence')
            rows.append({**{k: row[k] for k in fields}, 'threshold': THRESHOLD, 'runs': len(runs),
                         'positive_runs': positive, 'label_mismatch_runs': mismatches, **scores})
    return sorted(rows, key=lambda row: (-row['label_mismatch_runs'], row['timestamp'], row['clip_id']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round2', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    manifest = (args.round2 / 'manifest.json').read_bytes()
    manifest_hash = hashlib.sha256(manifest).hexdigest()
    rows = json.loads(manifest)
    for name in ('clip_id', 'pcm_sha256', 'date', 'parent'):
        grouping = defaultdict(set)
        for row in rows:
            grouping[row[name]].add(row['split'])
        if any(len(splits) != 1 for splits in grouping.values()):
            raise ValueError(f'Cross-split overlap in {name}')
    expected = {row['clip_id']: row for row in rows if row['split'] in SPLITS}
    predictions = {}
    for variant in VARIANTS:
        predictions['beats_lora', variant, SEED] = load_archived(args.round2, variant, expected)
    for config_file in (args.out / 'runs').glob('*/run.json'):
        config = json.loads(config_file.read_text(encoding='utf-8'))
        if config['manifest_sha256'] != manifest_hash:
            raise ValueError(f'Wrong manifest hash in {config_file}')
        key = (config['model'], config['variant'], config['seed'])
        if key in predictions:
            raise ValueError(f'Duplicate results for {key}')
        predictions[key] = read_results(config_file.parent / 'predictions.csv', expected)
    for config_file in (args.out / 'lora_repeats').glob('*/run.json'):
        config = json.loads(config_file.read_bytes())
        key = (config['model'], config['variant'], config['seed'])
        if config['manifest_sha256'] != manifest_hash or key in predictions:
            raise ValueError(f'Invalid repeat run metadata: {config_file}')
        data = []
        for split in SPLITS:
            scope = {clip_id: row for clip_id, row in expected.items() if row['split'] == split}
            data.extend(read_results(config_file.parent / f'{split}_predictions.csv', scope))
        predictions[key] = data
    missing = [(model, v) for model in MODEL_NAMES for v in VARIANTS if (model, v, SEED) not in predictions]
    if missing and not args.allow_partial:
        raise ValueError(f'Missing runs: {missing}')

    combined, groups, events, sensitivity = [], [], [], []
    for (model, variant, seed), data in sorted(predictions.items()):
        for split in SPLITS:
            identity = {'model': model, 'variant': variant, 'seed': seed, 'split': split}
            subset = [row for row in data if row['split'] == split]
            combined.append(comparison_row(identity, subset))
            locations = defaultdict(list)
            for row in subset:
                locations[row['material'], row['target'], row['date'], row['parent']].append(row)
            for (material, target, day, parent), windows in sorted(locations.items()):
                groups.append({**identity, 'material': material, 'target': target, 'date': day, 'parent': parent,
                               'n': len(windows), **detection(windows)})
            events.extend({**identity, **rec} for rec in alarm_events(subset))
            for threshold in (0.3, 0.5, 0.7):
                for material in (RICE, 'other_grain'):
                    scope = [r for r in subset if (r['material'] == RICE) == (material == RICE)]
                    sensitivity.append({**identity, 'threshold': threshold, 'material': material, **detection(scope, threshold)})

    write_csv(args.out / 'comparison.csv', combined)
    write_csv(args.out / 'by_recording.csv', groups)
    write_csv(args.out / 'alarm_events.csv', events)
    write_csv(args.out / 'threshold_sensitivity.csv', sensitivity)
    review = review_windows(predictions)
    if review:
        write_csv(args.out / 'lora_d_review.csv', review)
    verification = {'manifest_sha256': manifest_hash, 'manifest_windows': len(rows), 'model_variant_seed_runs': len(predictions),
                    'coverage': {split: len({row['date'] for row in rows if row['split'] == split})
                                 for split in ('train', *SPLITS)}, 'missing_primary_combinations': missing}
    (args.out / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(verification, indent=2))


if __name__ == '__main__':
    main()
