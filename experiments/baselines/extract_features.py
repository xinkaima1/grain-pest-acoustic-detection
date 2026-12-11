"""Extract window features using the existing A-SPID and BEATs pipeline."""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round2", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--kind", choices=("beats", "mfcc"), required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def load_round2(folder):
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location("round2_train", folder / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_features(path, rows, shape, dtype, batch_size, fn):
    pending = path.with_suffix(".partial.npy")
    features = np.lib.format.open_memmap(pending, mode="w+", dtype=dtype, shape=shape)
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            end = min(start + batch_size, len(rows))
            features[start:end] = fn(start, end)
            if start % (batch_size * 40) == 0 or end == len(rows):
                print(f"{path.stem}: {end}/{len(rows)}", flush=True)
    features.flush()
    del features
    pending.replace(path)


def extract_beats(round2, rows, config, path, batch_size):
    fbanks = round2.fbank_cache(rows, config)
    model = round2.backbone()

    def batch_features(start, end):
        batch = torch.from_numpy(fbanks[start:end].copy()).to(round2.DEVICE)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = round2.encoder(model, batch).mean(dim=1)
        return result.float().cpu().numpy()

    write_features(path, rows, (len(rows), model.cfg.encoder_embed_dim), np.float32, batch_size, batch_features)


def extract_mfcc(round2, rows, path, batch_size):
    torch.set_num_threads(2)
    sample_rate = 16000
    resample = torchaudio.transforms.Resample(round2.RATE, sample_rate)
    transform = torchaudio.transforms.MFCC(
        sample_rate=sample_rate,
        n_mfcc=40,
        log_mels=True,
        melkwargs={"n_fft": 512, "win_length": 400, "hop_length": 160, "n_mels": 80},
    )

    def batch_features(start, end):
        waveforms = torch.from_numpy(np.stack([round2.read_audio(row) for row in rows[start:end]]))
        return transform(resample(waveforms)).numpy().astype(np.float16)

    write_features(path, rows, (len(rows), 40, 1001), np.float16, batch_size, batch_features)


def main():
    args = arguments()
    folder = args.round2.resolve()
    config = json.loads((folder / "four_group_results" / "configuration.json").read_bytes())
    manifest = (folder / "manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != config["manifest_sha256"]:
        raise ValueError("Round 2 manifest differs from the archived experiment")
    rows = json.loads(manifest)
    round2 = load_round2(folder)
    args.cache.mkdir(parents=True, exist_ok=True)
    path = args.cache / f"{args.kind}.npy"
    if args.kind == "beats":
        with round2.CHECKPOINT.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != config["checkpoint_sha256"]:
            raise ValueError("BEATs checkpoint differs from Round 2")
        extract_beats(round2, rows, config, path, args.batch_size)
    else:
        extract_mfcc(round2, rows, path, args.batch_size)
    metadata = {"manifest_sha256": config["manifest_sha256"], "torch": torch.__version__,
                "torchaudio": torchaudio.__version__, "rows": len(rows)}
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
