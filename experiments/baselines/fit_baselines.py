"""Fit baseline models on the exact archived Round 2 training draws."""

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np


MODELS = ("beats_linear", "mfcc_cnn", "mfcc_svm")
PRIMARY_SEED = 20261130


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round2", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--variants", choices=list("ABCD"), nargs="+", default=list("DABC"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[PRIMARY_SEED])
    return parser.parse_args()


def archived_draws(round2, variant, rows):
    index = {row["clip_id"]: i for i, row in enumerate(rows)}
    path = round2 / "four_group_results" / variant / "steps.jsonl"
    with path.open(encoding="utf-8-sig") as stream:
        draws = np.array([[index[clip_id] for clip_id in json.loads(line)["clip_ids"]] for line in stream])
    if draws.shape != (1120, 8):
        raise ValueError(f"Unexpected training plan shape for {variant}: {draws.shape}")
    if any(rows[i]["split"] != "train" for i in set(draws.flat)):
        raise ValueError("Archived training plan includes held out windows")
    return draws, hashlib.sha256(path.read_bytes()).hexdigest()


def svm_features(features):
    result = []
    for start in range(0, len(features), 64):
        batch = features[start:start + 64].astype(np.float32)
        delta = batch[:, :, 2:] - batch[:, :, :-2]
        result.append(np.concatenate((batch.mean(2), batch.std(2), delta.mean(2), delta.std(2)), axis=1))
    return np.concatenate(result)


def train_svm(data, labels, draws, destination):
    import sklearn
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    ids, counts = np.unique(draws, return_counts=True)
    weights = counts / counts.mean()
    scaler = StandardScaler().fit(data[ids], sample_weight=weights)
    model = SVC(C=1.0, kernel="rbf", gamma="scale", cache_size=384)
    model.fit(scaler.transform(data[ids]), labels[ids], sample_weight=weights)
    decisions = model.decision_function(scaler.transform(data))
    scores = 1 / (1 + np.exp(-np.clip(decisions, -80, 80)))
    np.savez_compressed(destination / "weights.npz", support_vectors=model.support_vectors_,
                        dual_coef=model.dual_coef_[0], intercept=model.intercept_, gamma=model._gamma,
                        mean=scaler.mean_, scale=scaler.scale_)
    return scores.tolist(), {"sklearn": sklearn.__version__, "support_vectors": int(model.support_.size),
                            "threshold": "margin >= 0; sigmoid of margin for ordering, not calibrated"}


def cnn_model(torch):
    from torch import nn

    class MfccCnn(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, 5, stride=(2, 4), padding=2), nn.BatchNorm2d(16), nn.ReLU(),
                nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.BatchNorm2d(24), nn.ReLU(),
                nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            )
            self.head = nn.Linear(64, 2)

        def forward(self, input_tensor):
            feature_map = self.features(input_tensor.unsqueeze(1))
            pooled = torch.cat((feature_map.mean(dim=(2, 3)), feature_map.amax(dim=(2, 3))), dim=1)
            return self.head(pooled)

    return MfccCnn()


def train_torch(data, labels, draws, seed, model_name, destination):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    needs_normalization = model_name == "mfcc_cnn"
    if needs_normalization:
        ids = np.unique(draws)
        total = np.zeros(data.shape[1], dtype=np.float64)
        squared = np.zeros_like(total)
        for start in range(0, len(ids), 64):
            batch = data[ids[start:start + 64]].astype(np.float32)
            total += batch.sum(axis=(0, 2), dtype=np.float64)
            squared += np.square(batch).sum(axis=(0, 2), dtype=np.float64)
        sample_count = len(ids) * data.shape[-1]
        mean = total / sample_count
        scale = np.maximum(squared / sample_count - mean**2, 1e-8)**0.5
        normalization = torch.tensor(np.stack((mean, scale)), device=device, dtype=torch.float32)[:, :, None]
        model = cnn_model(torch).to(device)
        learning_rate = 1e-3
    else:
        normalization = None
        model = nn.Linear(data.shape[1], 2).to(device)
        learning_rate = 2e-4

    values = torch.from_numpy(data.copy()).to(device)
    targets = torch.tensor(labels, device=device, dtype=torch.long)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    def features(ids):
        batch = values[ids].float()
        if normalization is not None:
            batch = (batch - normalization[0]) / normalization[1]
        return batch

    with (destination / "training_loss.jsonl").open("w", encoding="utf-8") as stream:
        for step, ids in enumerate(draws, 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(features(ids))
                loss = nn.functional.cross_entropy(output, targets[ids])
            loss.backward()
            optimizer.step()
            if step % 80 == 0 or step == 1:
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss on step {step}")
                stream.write(json.dumps({"step": step, "minibatch_loss": loss.item()}) + "\n")
                print(f"{destination.name} {step}/{len(draws)} loss={loss.item():.5f}", flush=True)

    model.eval()
    scores = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(data), 64):
            batch = features(slice(start, start + 64))
            scores.extend(model(batch).float().softmax(dim=1)[:, 1].tolist())

    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "normalization": normalization.cpu() if normalization is not None else None},
               destination / "weights.pt")
    return scores, {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(device),
                    "learning_rate": learning_rate, "parameters": sum(p.numel() for p in model.parameters()),
                    "frozen_backbone_parameters": 90311792 if model_name == "beats_linear" else 0,
                    "threshold": 0.5}


def save_scores(rows, scores, destination):
    fields = ["clip_id", "split", "date", "parent", "timestamp", "source_frame", "material", "target",
              "label", "label_evidence", "score"]
    output = destination / "predictions.csv"
    pending = output.with_suffix(".partial.csv")
    with pending.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**row, "score": score} for row, score in zip(rows, scores) if row["split"] != "train")
    pending.replace(output)


def main():
    args = parse_args()
    raw_manifest = (args.round2 / "manifest.json").read_bytes()
    manifest_hash = hashlib.sha256(raw_manifest).hexdigest()
    rows = json.loads(raw_manifest)
    labels = np.array([row["label"] for row in rows], dtype=np.int64)
    kind = "beats" if args.model == "beats_linear" else "mfcc"
    metadata = json.loads((args.cache / f"{kind}.json").read_bytes())
    if metadata["manifest_sha256"] != manifest_hash:
        raise ValueError("Feature array was extracted on a different manifest")
    data = np.load(args.cache / f"{kind}.npy", mmap_mode="r")
    if args.model == "mfcc_svm":
        data = svm_features(data)
        if args.seeds != [PRIMARY_SEED]:
            raise ValueError("SVM is deterministic; use one primary run")
    for seed in args.seeds:
        for variant in args.variants:
            draws, draw_hash = archived_draws(args.round2, variant, rows)
            destination = args.out / "runs" / f"{args.model}__{variant}__{seed}"
            destination.mkdir(parents=True, exist_ok=True)
            started = time.monotonic()
            if args.model == "mfcc_svm":
                scores, config = train_svm(data, labels, draws, destination)
            else:
                scores, config = train_torch(data, labels, draws, seed, args.model, destination)
            if len(scores) != len(rows) or not all(math.isfinite(score) for score in scores):
                raise ValueError("Expected a finite score for every manifest row")
            save_scores(rows, scores, destination)
            config.update(model=args.model, variant=variant, seed=seed, manifest_sha256=manifest_hash,
                          training_draws_sha256=draw_hash, unique_training_windows=len(np.unique(draws)),
                          training_draws=draws.size, training_steps=len(draws), feature_cache=metadata,
                          elapsed_seconds=round(time.monotonic() - started, 2))
            (destination / "run.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            print(f"Finished {destination.name} in {config['elapsed_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
