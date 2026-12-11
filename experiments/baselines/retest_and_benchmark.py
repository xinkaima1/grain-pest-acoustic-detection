"""Re-score additional negative controls and time inference on local WSL hardware."""

import argparse
import csv
import hashlib
import json
import platform
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torchaudio

from extract_features import load_round2
from fit_baselines import cnn_model, svm_features


def build_predictors(round2, output):
    from evaluate_previous_on_mealworm import load_adapter

    device = round2.DEVICE
    mfcc = torchaudio.transforms.MFCC(
        sample_rate=16000, n_mfcc=40, log_mels=True,
        melkwargs={'n_fft': 512, 'win_length': 400, 'hop_length': 160, 'n_mels': 80},
    )
    svm = dict(np.load(output / 'runs' / 'mfcc_svm__D__20261130' / 'weights.npz'))
    support_norms = np.square(svm['support_vectors']).sum(1)

    def predict_svm(wave):
        features = svm_features(mfcc(wave).numpy().astype(np.float16))
        x = (features - svm['mean']) / svm['scale']
        distances = np.square(x).sum(1)[:, None] + support_norms - 2 * (x @ svm['support_vectors'].T)
        decision = np.exp(-svm['gamma'] * np.maximum(distances, 0)) @ svm['dual_coef'] + svm['intercept']
        return 1 / (1 + np.exp(-np.clip(decision, -80, 80)))

    cnn_state = torch.load(output / 'runs' / 'mfcc_cnn__D__20261130' / 'weights.pt', weights_only=True, map_location='cpu')
    cnn = cnn_model(torch).to(device).eval()
    cnn.load_state_dict(cnn_state['state_dict'])
    cnn_scaler = cnn_state['normalization'].to(device)

    def predict_cnn(wave):
        values = mfcc(wave).half().to(device).float()
        values = (values - cnn_scaler[0]) / cnn_scaler[1]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return cnn(values).float().softmax(dim=1)[:, 1].cpu().numpy()

    beats = round2.backbone()
    linear = torch.nn.Linear(beats.cfg.encoder_embed_dim, 2, device=device).eval()
    linear_state = torch.load(output / 'runs' / 'beats_linear__D__20261130' / 'weights.pt', weights_only=True, map_location='cpu')
    linear.load_state_dict(linear_state['state_dict'])
    lora, lora_head = load_adapter(round2.ROOT / 'four_group_results' / 'D' / 'adapter.pt')

    def predict_beats(model, head, waveform):
        waveform = waveform.to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            features = round2.encoder(model, model.preprocess(waveform)).mean(dim=1)
            return head(features).float().softmax(dim=1)[:, 1].cpu().numpy()

    return {'mfcc_svm': predict_svm, 'mfcc_cnn': predict_cnn,
            'beats_linear': lambda waveform: predict_beats(beats, linear, waveform),
            'beats_lora': lambda waveform: predict_beats(lora, lora_head, waveform)}


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round2', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    round2 = load_round2(args.round2.resolve())
    from score_d_negative_retest import negative_cohorts

    cfg = json.loads((round2.ROOT / 'four_group_results' / 'configuration.json').read_bytes())
    with round2.CHECKPOINT.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != cfg['checkpoint_sha256']:
            raise ValueError('Checkpoint SHA-256 differs from the original D experiment')
    rows = [row for row in negative_cohorts() if row['cohort'] != 'training_seen' and row['cohort'].startswith('independent_')]
    original_manifest = json.loads((round2.ROOT / 'manifest.json').read_bytes())
    main_tests = [r for r in original_manifest if r['split'] == 'test']
    timing_rows = [main_tests[i] for i in np.linspace(0, len(main_tests) - 1, 48, dtype=int)]
    if len(rows) != 466:
        raise ValueError(f'Expected all 466 independent-date negative windows; found {len(rows)}')
    waveforms = torch.from_numpy(np.stack([round2.read_audio(row) for row in [*rows, *timing_rows]]))
    cpu_resample = torchaudio.transforms.Resample(round2.RATE, 16000)
    gpu_resample = torchaudio.transforms.Resample(round2.RATE, 16000).to(round2.DEVICE)
    all_scores, stats, timings = [], [], []

    for name, predictor in build_predictors(round2, args.out).items():
        device = round2.DEVICE if name.startswith('beats_') else torch.device('cpu')
        resample = gpu_resample if device.type == 'cuda' else cpu_resample
        path = (round2.ROOT / 'four_group_results' / 'D' / 'test_predictions.csv' if name == 'beats_lora'
                else args.out / 'runs' / f'{name}__D__20261130' / 'predictions.csv')
        prior = {row['clip_id']: float(row['score']) for row in read_csv(path)}
        model_scores = []
        elapsed_ms = []
        with torch.inference_mode():
            for start in range(0, len(rows), 8):
                inputs = waveforms[start:min(start + 8, len(rows))].to(device)
                model_scores.extend(predictor(resample(inputs)))
            for i in range(8):
                predictor(resample(waveforms[len(rows) + i:len(rows) + i + 1].to(device)))
            torch.cuda.synchronize()
            start_alloc = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            for i in range(len(timing_rows)):
                start = time.perf_counter()
                predictor(resample(waveforms[len(rows) + i:len(rows) + i + 1].to(device)))
                torch.cuda.synchronize()
                elapsed_ms.append((time.perf_counter() - start) * 1000)

        grouped = defaultdict(list)
        for row, score in zip(rows, model_scores):
            identity = {field: row[field] for field in ('clip_id', 'cohort', 'date', 'parent', 'material', 'pcm_sha256')}
            item = {'model': name, **identity, 'score': float(score), 'false_positive': int(score >= 0.5)}
            all_scores.append(item)
            grouped[row['cohort'], row['material']].append(item)
        for (cohort, material), group in sorted(grouped.items()):
            mismatches = sum(r['false_positive'] != (prior[r['clip_id']] >= 0.5) for r in group if r['clip_id'] in prior)
            if cohort == 'independent_in_scope' and mismatches:
                raise ValueError(f'{name} failed to reproduce held-out corn decisions: {mismatches}')
            stats.append({'model': name, 'cohort': cohort, 'material': material, 'windows': len(group),
                          'recording_dates': len({r['date'] for r in group}), 'parents': len({r['parent'] for r in group}),
                          'false_positives': sum(r['false_positive'] for r in group),
                          'false_positive_rate': sum(r['false_positive'] for r in group) / len(group)})
        footprint = 0
        if name in ('beats_lora', 'beats_linear'):
            footprint += round2.CHECKPOINT.stat().st_size
        stored = (round2.ROOT / 'four_group_results' / 'D' / 'adapter.pt' if name == 'beats_lora' else
                  args.out / 'runs' / f'{name}__D__20261130' / ('weights.npz' if name == 'mfcc_svm' else 'weights.pt'))
        footprint += stored.stat().st_size
        timings.append({'model': name, 'windows_timed': len(timing_rows), 'batch': 1,
                        'median_ms': float(np.median(elapsed_ms)), 'p95_ms': float(np.percentile(elapsed_ms, 95)),
                        'seconds_per_input_window': 10, 'checkpoint_disk_bytes': footprint,
                        'peak_extra_cuda_allocated_mib': round(max(0, torch.cuda.max_memory_allocated() - start_alloc) / 2**20, 3)})
        print(f'{name}: median {timings[-1]["median_ms"]:.2f} ms, 59 in-scope decisions reproduced', flush=True)
    write_csv(args.out / 'supplemental_negative_predictions.csv', all_scores)
    write_csv(args.out / 'supplemental_negative_summary.csv', stats)
    write_csv(args.out / 'inference_benchmark.csv', timings)
    benchmark_metadata = {'gpu': torch.cuda.get_device_name(), 'platform': platform.platform(), 'torch': torch.__version__,
                          'omp_threads': 2, 'scope': '24kHz normalized PCM already in CPU RAM through resampling, features, and score',
                          'excludes': 'loading model or waveform from disk, communication, capture; CUDA metric excludes model weights',
                          'timed_clip_ids': [r['clip_id'] for r in timing_rows]}
    (args.out / 'inference_benchmark_environment.json').write_text(json.dumps(benchmark_metadata, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
