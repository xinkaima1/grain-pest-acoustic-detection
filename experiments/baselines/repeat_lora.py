"""Repeat D-group LoRA fitting with additional initialization seeds and archived training draws."""

import argparse
import hashlib
import json
from pathlib import Path

from extract_features import load_round2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round2', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    args = parser.parse_args()
    round2 = load_round2(args.round2.resolve())
    folder = args.round2 / 'four_group_results'
    config = json.loads((folder / 'configuration.json').read_bytes())
    data = (args.round2 / 'manifest.json').read_bytes()
    if hashlib.sha256(data).hexdigest() != config['manifest_sha256']:
        raise ValueError('Unexpected Round 2 manifest')
    with round2.CHECKPOINT.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != config['checkpoint_sha256']:
            raise ValueError('Unexpected Round 2 checkpoint')
    rows = json.loads(data)
    cache = round2.fbank_cache(rows, config)
    sampling_seed = config['seed']
    original_sampling = round2.sampling_pools

    def fixed_sampling(*sampling_args, **sampling_kwargs):
        seed = round2.SEED
        round2.SEED = sampling_seed
        try:
            return original_sampling(*sampling_args, **sampling_kwargs)
        finally:
            round2.SEED = seed

    round2.sampling_pools = fixed_sampling
    for seed in args.seeds:
        if seed == sampling_seed:
            raise ValueError('The primary seed is already archived')
        round2.SEED = seed
        destination = args.out / 'lora_repeats' / str(seed)
        destination.mkdir(parents=True, exist_ok=False)
        repeat_config = {**config, 'seed': seed, 'sampling_seed': sampling_seed}
        round2.train_variant('D', rows, cache, repeat_config, destination)
        archived_path = folder / 'D' / 'steps.jsonl'
        with archived_path.open(encoding='utf-8-sig') as original, (destination / 'steps.jsonl').open(encoding='utf-8') as repeated:
            original_draws = [json.loads(line)['clip_ids'] for line in original]
            repeated_draws = [json.loads(line)['clip_ids'] for line in repeated]
        if original_draws != repeated_draws:
            raise ValueError('The repeated LoRA training saw a different sample schedule')
        evidence = {'model': 'beats_lora', 'variant': 'D', 'seed': seed, 'manifest_sha256': config['manifest_sha256'],
                    'training_draws_sha256': hashlib.sha256(archived_path.read_bytes()).hexdigest()}
        (destination / 'run.json').write_text(json.dumps(evidence, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
