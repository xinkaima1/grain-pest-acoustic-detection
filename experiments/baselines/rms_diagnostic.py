"""Test whether broadband RMS alone separates the Round 2 labels."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from extract_features import load_round2
from fit_baselines import archived_draws
from summarize import detection


def optimize_cut(rms, labels, draws):
    levels = rms[draws.ravel()]
    y = labels[draws.ravel()]
    unique, ranks = np.unique(levels, return_inverse=True)
    positive = np.cumsum(np.bincount(ranks, weights=y)) / y.sum()
    negative = np.cumsum(np.bincount(ranks, weights=1 - y)) / (1 - y).sum()
    best_below = np.argmax(positive - negative)
    best_above = np.argmax(negative - positive)
    if positive[best_below] - negative[best_below] >= negative[best_above] - positive[best_above]:
        return unique[best_below], -1, (positive[best_below] - negative[best_below] + 1) / 2
    return unique[best_above], 1, (negative[best_above] - positive[best_above] + 1) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round2', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    round2 = load_round2(args.round2.resolve())
    raw_manifest = (args.round2 / 'manifest.json').read_bytes()
    config = json.loads((args.round2 / 'four_group_results' / 'configuration.json').read_bytes())
    if hashlib.sha256(raw_manifest).hexdigest() != config['manifest_sha256']:
        raise ValueError('Round 2 manifest differs from archive')
    rows = json.loads(raw_manifest)
    labels = np.array([row['label'] for row in rows])
    power = np.array([np.square(round2.read_audio(row), dtype=np.float64).mean() for row in rows])
    rms = 10 * np.log10(np.maximum(power, 1e-20))
    results = []
    for variant in 'ABCD':
        draws, draw_hash = archived_draws(args.round2, variant, rows)
        threshold, direction, train_bacc = optimize_cut(rms, labels, draws)
        prediction = rms <= threshold if direction == -1 else rms > threshold
        for split in ('validation', 'test'):
            for scope in ('rice', 'other_grain', 'all'):
                subset = [{'label': row['label'], 'score': int(guess)} for row, guess in zip(rows, prediction)
                          if row['split'] == split and (scope == 'all' or (row['material'] == 'Rice') == (scope == 'rice'))]
                results.append({'variant': variant, 'split': split, 'scope': scope,
                                'threshold_dbfs': threshold, 'positive_side': '<=' if direction < 0 else '>',
                                'training_draws_balanced_accuracy': train_bacc,
                                'training_draws_sha256': draw_hash, **detection(subset)})
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'rms_only_diagnostic.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print('Finished the single-amplitude control for all four training combinations')


if __name__ == '__main__':
    main()
