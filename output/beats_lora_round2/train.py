"""Run four date-blocked BEATs LoRA experiments with a shared test manifest."""

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchaudio.transforms import Resample

from prepare import FRAME_BYTES, MEALWORM, MATERIALS, RATE, RICE, ROOT, SECONDS, SMOKE, TAXA, write_json

sys.path.insert(0, str(SMOKE))
from train_smoke import BEATs, BEATsConfig, LORA_TARGETS, LoRALinear

CHECKPOINT = SMOKE / "BEATs_iter3.pt"
VARIANTS = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}
SEED = 20261130
DEVICE = torch.device("cuda:0")
EVAL_BATCH_SIZE = 12


def backbone():
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = BEATs(BEATsConfig(checkpoint["cfg"]))
    if model.predictor is not None:
        raise ValueError("Expected the self-supervised BEATs model")
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.requires_grad_(False).to(DEVICE).eval()


def encoder(model, fbanks):
    # Same patch-feature path as BEATs.extract_features for fixed, unpadded windows.
    patches = model.patch_embedding(fbanks.unsqueeze(1))
    patches = model.layer_norm(patches.flatten(2).transpose(1, 2))
    if model.post_extract_proj is not None:
        patches = model.post_extract_proj(patches)
    features, _ = model.encoder(model.dropout_input(patches), padding_mask=None)
    return features


def read_audio(row):
    with (ROOT / row["pcm_path"]).open("rb") as stream:
        stream.seek(row["pcm_offset_bytes"])
        pcm = stream.read(row["clip_frames"] * FRAME_BYTES)
    if hashlib.sha256(pcm).hexdigest() != row["pcm_sha256"]:
        raise ValueError(f"PCM content does not match the manifest: {row['clip_id']}")
    bytes_ = np.frombuffer(pcm, dtype=np.uint8).reshape(-1, FRAME_BYTES).astype(np.int32)
    integer = bytes_[:, 0] | (bytes_[:, 1] << 8) | (bytes_[:, 2] << 16)
    signed = (integer ^ (1 << 23)) - (1 << 23)
    return signed.astype(np.float32) / (1 << 23)


def fbank_cache(rows, configuration):
    path = ROOT / "fbank.npy"
    meta_path = ROOT / "fbank_metadata.json"
    identity = {key: configuration[key] for key in ("manifest_sha256", "checkpoint_sha256", "input_hz", "clip_seconds")}
    if path.is_file() and meta_path.is_file() and json.loads(meta_path.read_bytes()) == identity:
        features = np.load(path, mmap_mode="r")
        if features.shape == (len(rows), 998, 128) and features.dtype == np.float32:
            return features
    model = backbone()
    resample = Resample(RATE, configuration["input_hz"]).to(DEVICE)
    pending = path.with_suffix(".partial.npy")
    features = np.lib.format.open_memmap(pending, mode="w+", dtype=np.float32, shape=(len(rows), 998, 128))
    with torch.inference_mode():
        for start in range(0, len(rows), 24):
            batch = rows[start:start + 24]
            signals = resample(torch.from_numpy(np.stack([read_audio(row) for row in batch])).to(DEVICE))
            if signals.shape[1] != configuration["input_hz"] * SECONDS:
                raise ValueError("Unexpected resampled length")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                filtered = model.preprocess(signals)
                if start == 0:
                    direct, _ = model.extract_features(signals[:2])
                    from_cache = encoder(model, filtered[:2])
                    torch.testing.assert_close(from_cache, direct, rtol=0, atol=0)
            features[start:start + len(batch)] = filtered.float().cpu().numpy()
            if start % 480 == 0 or start + len(batch) == len(rows):
                print(f"BEATs fbank {start + len(batch)}/{len(rows)}", flush=True)
    features.flush()
    del features, model, resample
    pending.replace(path)
    write_json(meta_path, identity)
    return np.load(path, mmap_mode="r")


class ShuffledPool:
    def __init__(self, ids, seed):
        if not ids:
            raise ValueError("Empty training pool")
        self.ids = list(ids)
        self.rng = random.Random(seed)
        self.pending = []

    def take(self, count):
        picked = []
        while len(picked) < count:
            if not self.pending:
                self.pending = self.rng.sample(self.ids, k=len(self.ids))
            clip = self.pending.pop()
            if clip not in picked:
                picked.append(clip)
            elif len(self.ids) < count:
                raise ValueError("Not enough distinct examples for a batch")
        return picked


def sampling_pools(rows, mixing):
    buckets = defaultdict(list)
    for i, row in enumerate(rows):
        if row["split"] == "train":
            buckets[row["label"], row["material"]].append(i)
    pools = {}
    for label in (0, 1):
        pools[label] = {"rice": ShuffledPool(buckets[label, RICE], SEED + label)}
        if mixing[label]:
            extras = [i for (state, grain), ids in buckets.items() if state == label and grain != RICE for i in ids]
            pools[label]["other"] = ShuffledPool(extras, SEED + label + 100)
    return pools


def training_batch(pools):
    ids = []
    for label in (0, 1):
        pools_for_label = pools[label]
        other = pools_for_label.get("other")
        other_count = (1 + label) if other else 0
        ids.extend(pools_for_label["rice"].take(4 - other_count))
        if other is not None:
            ids.extend(other.take(other_count))
    return ids


def counts(rows):
    return {"clips": len(rows), "minutes": round(len(rows) * SECONDS / 60, 2),
            "days": len({row["date"] for row in rows}), "prefixes": len({row["parent"] for row in rows}),
            "positive": sum(row["label"] for row in rows), "negative": sum(1 - row["label"] for row in rows),
            "by_material": dict(sorted(Counter(row["material"] for row in rows).items()))}


def auc(scores):
    positive = sum(row["label"] for row in scores)
    negative = len(scores) - positive
    if not positive or not negative:
        return None
    negatives_before = 0
    wins = 0
    for _, ties in groupby(sorted(scores, key=lambda row: row["score"]), key=lambda row: row["score"]):
        labels = [row["label"] for row in ties]
        positives_here = sum(labels)
        negatives_here = len(labels) - positives_here
        wins += positives_here * (negatives_before + negatives_here / 2)
        negatives_before += negatives_here
    return wins / (positive * negative)


def detection_stats(scores, threshold):
    positives = [row for row in scores if row["label"] == 1]
    negatives = [row for row in scores if row["label"] == 0]
    tp = sum(row["score"] >= threshold for row in positives)
    fp = sum(row["score"] >= threshold for row in negatives)
    return {"positive": len(positives), "negative": len(negatives), "tp": tp, "fp": fp,
            "fn": len(positives) - tp, "tn": len(negatives) - fp,
            "recall": tp / len(positives) if positives else None,
            "false_positive_rate": fp / len(negatives) if negatives else None,
            "score_mean": sum(row["score"] for row in scores) / len(scores) if scores else None,
            "auc": auc(scores)}


def metrics(predictions, threshold):
    scopes = {
        "all": predictions,
        "white_rice": [row for row in predictions if row["material"] == RICE],
        "other_grain": [row for row in predictions if row["material"] != RICE],
    }
    scopes.update({f"white_rice/{taxon}": [row for row in scopes["white_rice"] if row["target"] == taxon] for taxon in TAXA})
    scopes["white_rice/Tenebrio molitor (all stages)"] = [row for row in scopes["white_rice"] if row["target"] in MEALWORM]
    scopes.update({f"other_grain/{taxon}": [row for row in scopes["other_grain"] if row["target"] == taxon] for taxon in TAXA})
    scopes.update({f"material/{grain}": [row for row in predictions if row["material"] == grain]
                   for grain in sorted({row["material"] for row in predictions})})
    scopes.update({f"day/{date}": [row for row in predictions if row["date"] == date]
                   for date in sorted({row["date"] for row in predictions})})
    scopes.update({f"material_day/{grain}/{date}": [row for row in predictions if row["date"] == date and row["material"] == grain]
                   for grain, date in sorted({(row["material"], row["date"]) for row in predictions})})
    return {scope: detection_stats(subset, threshold) for scope, subset in scopes.items()}


def predict(model, head, features, rows, split):
    ids = [i for i, row in enumerate(rows) if row["split"] == split]
    predictions = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(ids), EVAL_BATCH_SIZE):
            batch = ids[start:start + EVAL_BATCH_SIZE]
            fbanks = torch.from_numpy(features[batch]).to(DEVICE)
            outputs = head(encoder(model, fbanks).mean(dim=1))
            scores = outputs.float().softmax(dim=1)[:, 1].cpu().tolist()
            if not all(math.isfinite(score) for score in scores):
                raise RuntimeError("Non-finite predictions")
            predictions.extend({**rows[i], "score": score} for i, score in zip(batch, scores))
    return predictions


def save_predictions(path, predictions):
    fields = ["clip_id", "split", "date", "parent", "timestamp", "source_path", "source_frame",
              "material", "target", "label", "label_evidence", "score"]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(predictions)


def train_variant(name, rows, features, configuration, destination):
    started = time.monotonic()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = backbone()
    for layer in model.encoder.layers[-2:]:
        for target in LORA_TARGETS:
            parent = layer.self_attn
            setattr(parent, target, LoRALinear(getattr(parent, target), configuration["rank"], configuration["alpha"]).to(DEVICE))
    head = nn.Linear(model.cfg.encoder_embed_dim, 2).to(DEVICE)
    trainable = {f"beats.{key}": value for key, value in model.named_parameters() if value.requires_grad}
    trainable.update({f"head.{key}": value for key, value in head.named_parameters()})
    trainable_count = sum(p.numel() for p in trainable.values())
    frozen_count = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    if (trainable_count, frozen_count) != (75_266, 90_311_792):
        raise RuntimeError(f"Unexpected parameter counts: {trainable_count}, {frozen_count}")
    optimizer = torch.optim.AdamW(list(trainable.values()), lr=configuration["learning_rate"])
    labels = torch.tensor([0] * 4 + [1] * 4, dtype=torch.long, device=DEVICE)
    mixing = VARIANTS[name]
    pools = sampling_pools(rows, mixing)
    allowed = {i for class_pools in pools.values() for pool in class_pools.values() for i in pool.ids}
    exposure = Counter()
    torch.cuda.reset_peak_memory_stats(DEVICE)
    with (destination / "steps.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for step in range(1, configuration["steps"] + 1):
            ids = training_batch(pools)
            exposure.update(ids)
            fbanks = torch.from_numpy(features[ids]).to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = head(encoder(model, fbanks).mean(dim=1))
                loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss for {name} at step {step}")
            loss.backward()
            optimizer.step()
            log.write(json.dumps({"step": step, "loss": loss.item(), "correct": (logits.argmax(1) == labels).sum().item(),
                                  "clip_ids": [rows[i]["clip_id"] for i in ids]}) + "\n")
            if step == 1 or step % 80 == 0 or step == configuration["steps"]:
                print(f"{name}: step {step}/{configuration['steps']} loss={loss.item():.4f} unique={len(exposure)}", flush=True)

    if not any(torch.count_nonzero(value).item() for key, value in trainable.items() if key.endswith(".up.weight")):
        raise RuntimeError(f"LoRA adapters did not update in {name}")
    if any(value.grad is not None for value in model.parameters() if not value.requires_grad):
        raise RuntimeError(f"Frozen weights received gradients in {name}")
    peak = round(torch.cuda.max_memory_allocated(DEVICE) / 2**20, 2)
    validation = predict(model, head, features, rows, "validation")
    test = predict(model, head, features, rows, "test")
    save_predictions(destination / "validation_predictions.csv", validation)
    save_predictions(destination / "test_predictions.csv", test)
    state = {"state_dict": {key: value.detach().cpu() for key, value in trainable.items()},
             "rank": configuration["rank"], "alpha": configuration["alpha"],
             "targets": LORA_TARGETS, "encoder_last_layers": 2, "configuration": configuration, "variant": name}
    pending = destination / "adapter.partial.pt"
    torch.save(state, pending)
    pending.replace(destination / "adapter.pt")

    with (destination / "training_exposure.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["clip_id", "draws"])
        writer.writerows((rows[i]["clip_id"], exposure[i]) for i in sorted(allowed))

    values = {"variant": name, "uses_other_grain_negative": mixing[0], "uses_other_grain_positive": mixing[1],
              "configuration": configuration, "frozen_parameters": frozen_count, "trainable_parameters": trainable_count,
              "train_available": counts([rows[i] for i in sorted(allowed)]), "train_seen": counts([rows[i] for i in sorted(exposure)]),
              "train_draws": sum(exposure.values()), "training_peak_allocated_mib": peak,
              "elapsed_seconds": round(time.monotonic() - started, 2),
              "validation": metrics(validation, configuration["threshold"]), "test": metrics(test, configuration["threshold"]),
              "test_threshold_sensitivity": {str(threshold): metrics(test, threshold) for threshold in (0.3, 0.5, 0.7)}}
    write_json(destination / "metrics.json", values)
    print(f"{name} saved in {values['elapsed_seconds']} s", flush=True)


def summary(destination):
    values = [json.loads(path.read_bytes()) for variant in VARIANTS if (path := destination / variant / "metrics.json").is_file()]
    write_json(destination / "comparison.json", values)
    with (destination / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variant", "available_training_clips", "unique_seen_training_clips", "training_draws",
                         "validation_rice_tp", "validation_rice_positive", "test_rice_tp", "test_rice_positive",
                         "test_rice_tribolium_tp", "test_rice_tribolium_positive", "test_rice_callosobruchus_tp",
                         "test_rice_callosobruchus_positive", "test_rice_mealworm_tp", "test_rice_mealworm_positive",
                         "test_rice_mealworm_adult_tp", "test_rice_mealworm_adult_positive",
                         "test_rice_mealworm_larva_tp", "test_rice_mealworm_larva_positive",
                         "test_other_grain_fp", "test_other_grain_negative",
                         "test_other_grain_tp", "test_other_grain_positive", "test_white_rice_negative"])
        for value in values:
            validation, test = value["validation"], value["test"]
            writer.writerow([value["variant"], value["train_available"]["clips"], value["train_seen"]["clips"], value["train_draws"],
                             validation["white_rice"]["tp"], validation["white_rice"]["positive"],
                             test["white_rice"]["tp"], test["white_rice"]["positive"],
                             test[f"white_rice/{TAXA[0]}"]["tp"], test[f"white_rice/{TAXA[0]}"]["positive"],
                             test[f"white_rice/{TAXA[1]}"]["tp"], test[f"white_rice/{TAXA[1]}"]["positive"],
                             test["white_rice/Tenebrio molitor (all stages)"]["tp"], test["white_rice/Tenebrio molitor (all stages)"]["positive"],
                             test[f"white_rice/{MEALWORM[0]}"]["tp"], test[f"white_rice/{MEALWORM[0]}"]["positive"],
                             test[f"white_rice/{MEALWORM[1]}"]["tp"], test[f"white_rice/{MEALWORM[1]}"]["positive"],
                             test["other_grain"]["fp"], test["other_grain"]["negative"],
                             test["other_grain"]["tp"], test["other_grain"]["positive"], test["white_rice"]["negative"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1120)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--out", type=Path, default=ROOT / "four_group_results")
    args = parser.parse_args()
    if args.steps < 1:
        raise ValueError("Training steps must be positive")
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The experiment requires CUDA BF16 support")
    destination = args.out.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    manifest_bytes = (ROOT / "manifest.json").read_bytes()
    rows = json.loads(manifest_bytes)
    if len({row["pcm_sha256"] for row in rows}) != len(rows):
        raise ValueError("Duplicate PCM digests in the frozen manifest")
    for key in ("date", "parent", "source_path"):
        scopes = defaultdict(set)
        for row in rows:
            scopes[row[key]].add(row["split"])
        if any(len(splits) != 1 for splits in scopes.values()):
            raise ValueError(f"The same {key} appears in more than one split")
    with CHECKPOINT.open("rb") as checkpoint_file:
        checkpoint_digest = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()
    configuration = {"seed": SEED, "steps": args.steps, "rank": 8, "alpha": 16, "targets": list(LORA_TARGETS),
                     "last_layers": 2, "batch_size": 8, "learning_rate": 0.0002, "threshold": 0.5,
                     "pooling": "mean across 496 patch tokens", "encoder_mode": "eval; LoRA gradients enabled",
                     "mixed_negative_batch": "3 white rice, 1 other grain",
                     "mixed_positive_batch": "2 white rice, 2 other grain",
                     "sampling": "shuffle per label and rice/other pool; cycle without replacement per pool",
                     "input_hz": 16_000, "source_hz": RATE, "clip_seconds": SECONDS, "channel": 4,
                     "included_materials": list(MATERIALS), "positive_targets": list(TAXA),
                     "gpu": torch.cuda.get_device_name(DEVICE), "torch": str(torch.__version__), "cuda": torch.version.cuda,
                     "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                     "checkpoint_sha256": checkpoint_digest}
    config_path = destination / "configuration.json"
    if config_path.is_file() and json.loads(config_path.read_bytes()) != configuration:
        raise ValueError(f"Run configuration changed. Select a new --out directory: {destination}")
    write_json(config_path, configuration)
    write_json(destination / "split_counts.json", {split: counts([row for row in rows if row["split"] == split])
                                                    for split in ("train", "validation", "test")})
    features = fbank_cache(rows, configuration)
    for variant in args.variants:
        group = destination / variant
        group.mkdir(exist_ok=True)
        if (group / "metrics.json").is_file() and (group / "adapter.pt").is_file():
            print(f"{variant} already saved", flush=True)
        else:
            train_variant(variant, rows, features, configuration, group)
        summary(destination)


if __name__ == "__main__":
    main()
