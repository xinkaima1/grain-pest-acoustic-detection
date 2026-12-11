"""Measure Opus size, fidelity and detector-score change in a local digital round trip."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torchaudio

from extract_features import load_round2


RATE = 16000
SECONDS = 10
BITRATE = 16000
WINDOW_SAMPLES = RATE * SECONDS


def command(args, buffer=None):
    result = subprocess.run(args, input=buffer, capture_output=True, check=True)
    return result.stdout


def choose_windows(rows, per_group):
    groups = defaultdict(list)
    for row in rows:
        if row['split'] == 'test':
            groups[row['material'], row['target'], row['label']].append(row)
    result = []
    for key in sorted(groups, key=str):
        group = sorted(groups[key], key=lambda row: row['clip_id'])
        indices = np.linspace(0, len(group) - 1, min(per_group, len(group)), dtype=np.int64)
        result.extend(group[i] for i in indices)
    return result


def roundtrip(waveform):
    pcm = np.rint(waveform * 32768).clip(-32768, 32767).astype('<i2')
    if len(pcm) != WINDOW_SAMPLES:
        raise ValueError('Input must contain exactly ten seconds of 16 kHz samples')
    cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-threads', '1']
    stream = command([*cmd, '-f', 's16le', '-ar', str(RATE), '-ac', '1', '-i', 'pipe:0', '-c:a', 'libopus',
                      '-b:a', str(BITRATE), '-vbr', 'off', '-application', 'audio', '-f', 'ogg', 'pipe:1'], pcm.tobytes())
    decoded = command([*cmd, '-f', 'ogg', '-i', 'pipe:0', '-f', 's16le', '-ar', str(RATE), '-ac', '1', 'pipe:1'], stream)
    received = np.frombuffer(decoded, dtype='<i2')
    if len(received) != len(pcm):
        raise ValueError(f'Unexpected frame count after decoding: {len(received)}')
    signal = pcm.astype(np.float32) / 32768
    recovered = received.astype(np.float32) / 32768
    energy = np.mean(np.square(signal, dtype=np.float64))
    error = np.mean(np.square(signal - recovered, dtype=np.float64))
    info = {'pcm_bytes': pcm.nbytes, 'ogg_opus_bytes': len(stream), 'decoded_bytes': len(decoded),
            'pcm_sha256': hashlib.sha256(pcm.tobytes()).hexdigest(),
            'ogg_sha256': hashlib.sha256(stream).hexdigest(),
            'signal_to_distortion_db': 10 * math.log10(energy / error) if energy and error else None}
    return info, signal, recovered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round2', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--per-group', type=int, default=8)
    args = parser.parse_args()
    if args.per_group < 1:
        raise ValueError('At least one clip per group is required')
    round2 = load_round2(args.round2.resolve())
    manifest = (args.round2 / 'manifest.json').read_bytes()
    archived = json.loads((args.round2 / 'four_group_results' / 'configuration.json').read_bytes())
    if hashlib.sha256(manifest).hexdigest() != archived['manifest_sha256']:
        raise ValueError('Round 2 manifest differs from archive')
    checkpoint = args.out / 'runs' / 'beats_linear__D__20261130' / 'weights.pt'
    config = json.loads(checkpoint.with_name('run.json').read_bytes())
    if config['manifest_sha256'] != archived['manifest_sha256']:
        raise ValueError('Selected linear-head weights use a different manifest')

    rows = choose_windows(json.loads(manifest), args.per_group)
    torch.set_num_threads(2)
    resampler = torchaudio.transforms.Resample(round2.RATE, RATE)
    source = [resampler(torch.from_numpy(round2.read_audio(row))).numpy() for row in rows]
    with ThreadPoolExecutor(max_workers=4) as workers:
        roundtrips = list(workers.map(roundtrip, source))

    model = round2.backbone()
    head = torch.nn.Linear(model.cfg.encoder_embed_dim, 2, device=round2.DEVICE)
    head.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu')['state_dict'])
    head.eval()
    scores = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for start in range(0, len(roundtrips), 8):
            pairs = roundtrips[start:start + 8]
            waveforms = torch.from_numpy(np.stack([wav for _, pcm, decoded in pairs for wav in (pcm, decoded)]))
            features, _ = model.extract_features(waveforms.to(round2.DEVICE))
            scores.extend(head(features.mean(dim=1)).float().softmax(dim=1)[:, 1].reshape(-1, 2).tolist())

    output_rows = []
    for row, (info, _, _), (dry, encoded) in zip(rows, roundtrips, scores):
        values = {k: row[k] for k in ('clip_id', 'date', 'parent', 'material', 'target', 'label')}
        difference = (dry >= 0.5) != (encoded >= 0.5)
        output_rows.append({**values, **info, 'pcm_score': dry, 'opus_score': encoded, 'decision_changed': int(difference)})
    with (args.out / 'opus_windows.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    encoded_sizes = [row['ogg_opus_bytes'] for row in output_rows]
    distortion = [row['signal_to_distortion_db'] for row in output_rows if row['signal_to_distortion_db'] is not None]
    count = len(rows)
    result = {'tested_windows': count, 'parent_recordings': len({r['parent'] for r in rows}),
              'clip_selection': 'evenly spaced sorted clip IDs within each test material/target/label stratum',
              'ffmpeg': command(['ffmpeg', '-version']).decode().splitlines()[0],
              'target_bits_per_second': BITRATE, 'container': 'Ogg', 'codec': 'libopus CBR, audio application',
              'pcm_bytes_per_window': WINDOW_SAMPLES * 2,
              'min_ogg_opus_bytes': min(encoded_sizes), 'median_ogg_opus_bytes': float(np.median(encoded_sizes)),
              'max_ogg_opus_bytes': max(encoded_sizes), 'decoded_windows_same_sample_count': count,
              'definitive_negative_windows': sum(not r['label'] for r in rows),
              'median_signal_to_distortion_db': float(np.median(distortion)) if distortion else None,
              'decision_changes_at_0_5': sum(row['decision_changed'] for row in output_rows),
              'median_absolute_score_change': float(np.median([abs(r['opus_score'] - r['pcm_score']) for r in output_rows])),
              'max_absolute_score_change': max(abs(r['opus_score'] - r['pcm_score']) for r in output_rows),
              'detector': 'Round 2 D frozen BEATs with primary-seed linear classifier',
              'scope': 'local encode/decode and inference, excluding microphones, probe, wireless, and battery'}
    (args.out / 'opus_summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
