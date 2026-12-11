"""Run D-group LoRA in restartable blocks using the primary run's exact sample order."""

import argparse
import hashlib
import json
import mmap
import time
from pathlib import Path

import numpy as np
import torch

from extract_features import load_round2
from fit_baselines import archived_draws


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round2', type=Path, required=True)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--block', type=int, default=200)
    parser.add_argument('--microbatch', type=int, help='Windows per forward pass; gradients accumulate over the archived batch')
    parser.add_argument('--progress-every', type=int, default=80)
    parser.add_argument('--cpu-threads', type=int, default=2)
    return parser.parse_args()


def save_torch(path, data):
    pending = path.with_suffix('.partial.pt')
    torch.save(data, pending)
    pending.replace(path)


def progress(seed, step, total, loss, speed):
    fraction = step / total
    filled = int(fraction * 28)
    bar = '#' * filled + '-' * (28 - filled)
    allocated = torch.cuda.memory_allocated() >> 20
    peak = torch.cuda.max_memory_allocated() >> 20
    linux_status = Path('/proc/self/status')
    if linux_status.is_file():
        rss_kib = next(int(line.split()[1]) for line in linux_status.read_text().splitlines() if line.startswith('VmRSS:'))
        memory = f'{rss_kib / 1024:.0f} MiB'
    else:
        memory = 'unavailable'
    eta = f'{(total - step) / speed:.0f}s' if speed else '--'
    detail = f'loss {loss:.6f}' if loss is not None else 'checkpoint loaded'
    print(f'{seed} [{bar}] {step:4}/{total} {fraction:6.1%} | {detail} | RAM {memory} | GPU {allocated} MiB (peak {peak} MiB) | ETA {eta}', flush=True)


def main():
    args = arguments()
    if args.cpu_threads <= 0 or args.progress_every <= 0 or (args.microbatch is not None and args.microbatch <= 0):
        raise ValueError('CPU threads, reporting interval and microbatch must be positive')
    torch.set_num_threads(args.cpu_threads)
    root = args.round2.resolve()
    round2 = load_round2(root)
    config = json.loads((root / 'four_group_results' / 'configuration.json').read_bytes())
    data = (root / 'manifest.json').read_bytes()
    if args.block <= 0 or hashlib.sha256(data).hexdigest() != config['manifest_sha256']:
        raise ValueError('Require a positive block length and the archived manifest')
    with round2.CHECKPOINT.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != config['checkpoint_sha256']:
            raise ValueError('Wrong BEATs checkpoint')
    rows = json.loads(data)
    draws, draw_hash = archived_draws(root, 'D', rows)
    if args.microbatch is not None:
        cache_path = root / 'fbank.npy'
        cache_meta = root / 'fbank_metadata.json'
        keys = ('manifest_sha256', 'checkpoint_sha256', 'input_hz', 'clip_seconds')
        if not cache_path.is_file() or not cache_meta.is_file() or json.loads(cache_meta.read_bytes()) != {k: config[k] for k in keys}:
            raise ValueError('The low-memory run requires the verified on-disk filterbank cache')
        features = np.load(cache_path, mmap_mode='r')
        if features.shape != (len(rows), 998, 128) or features.dtype != np.float32:
            raise ValueError('Unexpected filterbank cache dimensions')
        if hasattr(features._mmap, 'madvise') and hasattr(mmap, 'MADV_RANDOM'):
            features._mmap.madvise(mmap.MADV_RANDOM)
        round2.EVAL_BATCH_SIZE = min(round2.EVAL_BATCH_SIZE, args.microbatch * 4)
    else:
        features = round2.fbank_cache(rows, config)
    device = round2.DEVICE
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = round2.backbone()
    for layer in model.encoder.layers[-2:]:
        for target in round2.LORA_TARGETS:
            core = getattr(layer.self_attn, target)
            setattr(layer.self_attn, target, round2.LoRALinear(core, config['rank'], config['alpha']).to(device))
    head = torch.nn.Linear(model.cfg.encoder_embed_dim, 2).to(device)
    trainable = {f'beats.{key}': value for key, value in model.named_parameters() if value.requires_grad}
    trainable.update({f'head.{key}': value for key, value in head.named_parameters()})
    optimizer = torch.optim.AdamW(list(trainable.values()), lr=config['learning_rate'])
    targets = torch.tensor([row['label'] for row in rows], dtype=torch.long, device=device)
    identity = {'model': 'beats_lora', 'variant': 'D', 'seed': args.seed, 'manifest_sha256': config['manifest_sha256'],
                'checkpoint_sha256': config['checkpoint_sha256'], 'training_draws_sha256': draw_hash}
    microbatch = min(args.microbatch or draws.shape[1], draws.shape[1])
    if args.microbatch is not None:
        identity['microbatch_windows'] = microbatch
    begin = 0
    trajectory = []
    if args.state.is_file():
        state = torch.load(args.state, weights_only=True, map_location='cpu')
        if identity != state['identity'] or not 0 <= state['step'] <= len(draws):
            raise ValueError('The restart checkpoint belongs to a different experiment')
        with torch.no_grad():
            for key, param in trainable.items():
                param.copy_(state['state_dict'][key])
        optimizer.load_state_dict(state['optimizer'])
        begin, trajectory = state['step'], state['trajectory']

    end = min(begin + args.block, len(draws))
    started = time.monotonic()
    progress(args.seed, begin, len(draws), None, 0)
    for index in range(begin, end):
        ids = draws[index]
        optimizer.zero_grad(set_to_none=True)
        report = index == begin or (index + 1) % args.progress_every == 0 or index + 1 == end
        step_loss = torch.zeros((), device=device) if report else None
        for offset in range(0, len(ids), microbatch):
            batch_ids = ids[offset:offset + microbatch]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                values = torch.from_numpy(features[batch_ids]).to(device)
                scores = head(round2.encoder(model, values).mean(dim=1))
                loss = torch.nn.functional.cross_entropy(scores, targets[batch_ids])
                loss = loss * (len(batch_ids) / len(ids))
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at step {index + 1}')
            loss.backward()
            if report:
                step_loss.add_(loss.detach())
        optimizer.step()
        if report:
            value = step_loss.item()
            trajectory.append({'step': index + 1, 'minibatch_loss': value})
            speed = (index + 1 - begin) / max(time.monotonic() - started, 0.01)
            progress(args.seed, index + 1, len(draws), value, speed)

    args.state.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {key: value.detach().cpu() for key, value in trainable.items()}
    save_torch(args.state, {'step': end, 'identity': identity, 'state_dict': state_dict,
                            'optimizer': optimizer.state_dict(), 'trajectory': trajectory})
    if end < len(draws):
        return
    destination = args.out / 'lora_repeats' / str(args.seed)
    destination.mkdir(parents=True, exist_ok=True)
    for split in ('validation', 'test'):
        print(f'Evaluating {split} windows', flush=True)
        round2.save_predictions(destination / f'{split}_predictions.csv', round2.predict(model, head, features, rows, split))
    repeat_config = {**config, 'seed': args.seed, 'sampling_seed': config['seed']}
    save_torch(destination / 'adapter.pt', {'state_dict': state_dict, 'configuration': repeat_config,
                                            'variant': 'D', 'rank': config['rank'], 'alpha': config['alpha'],
                                            'targets': round2.LORA_TARGETS, 'encoder_last_layers': 2})
    (destination / 'training_loss.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in trajectory), encoding='utf-8')
    (destination / 'run.json').write_text(json.dumps({**identity, 'training_draws': draws.size, 'training_steps': len(draws),
                                                      'restart_block_steps': args.block}, indent=2) + '\n', encoding='utf-8')
    print('Finished LoRA restartable repeat', flush=True)


if __name__ == '__main__':
    main()
