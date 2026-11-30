"""Score the new mealworm test cohorts with the archived first-round models."""

import csv
import json

import numpy as np
import torch
from torch import nn

from prepare import MEALWORM, PREVIOUS, RICE, ROOT, write_json
from train import DEVICE, EVAL_BATCH_SIZE, LORA_TARGETS, LoRALinear, backbone, detection_stats, predict, save_predictions

RESULTS = "four_group_results"


def load_adapter(path):
    adapter = torch.load(path, weights_only=True, map_location="cpu")
    model = backbone()
    for layer in model.encoder.layers[-adapter["encoder_last_layers"]:]:
        for target in LORA_TARGETS:
            attention = layer.self_attn
            setattr(attention, target, LoRALinear(getattr(attention, target), adapter["rank"], adapter["alpha"]).to(DEVICE))
    head = nn.Linear(model.cfg.encoder_embed_dim, 2).to(DEVICE).eval()
    trainable = {f"beats.{key}": value for key, value in model.named_parameters() if value.requires_grad}
    trainable.update({f"head.{key}": value for key, value in head.named_parameters()})
    if set(trainable) != set(adapter["state_dict"]):
        raise ValueError(f"Adapter parameter names do not match the BEATs model: {path}")
    with torch.no_grad():
        for key, parameter in trainable.items():
            parameter.copy_(adapter["state_dict"][key])
    return model, head


def read_predictions(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {row["clip_id"]: {**row, "score": float(row["score"]), "label": int(row["label"])}
                for row in csv.DictReader(stream)}


def main():
    torch.set_num_threads(2)
    previous = PREVIOUS / RESULTS
    current = ROOT / RESULTS
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    features = np.load(ROOT / "fbank.npy", mmap_mode="r")
    keys = ("checkpoint_sha256", "input_hz", "clip_seconds", "pooling", "channel", "threshold")
    older = json.loads((previous / "configuration.json").read_bytes())
    newer = json.loads((current / "configuration.json").read_bytes())
    if any(older[key] != newer[key] for key in keys):
        raise ValueError("Scoring settings or BEATs checkpoints differ between rounds")
    if features.shape[0] != len(manifest):
        raise ValueError("Feature cache and manifest have different sample counts")
    front_end = json.loads((ROOT / "fbank_metadata.json").read_bytes())
    if any(newer[key] != front_end[key] for key in ("manifest_sha256", "checkpoint_sha256", "clip_seconds", "input_hz")):
        raise ValueError("Feature cache does not match the current test split")

    output = current / "mealworm_round1_vs_round2"
    output.mkdir(exist_ok=True)
    threshold = newer["threshold"]
    results = []
    reload_checks = {}
    test_rows = [row for row in manifest if row["split"] == "test"]
    check_ids = {row["clip_id"] for row in test_rows[:EVAL_BATCH_SIZE]}
    check_manifest = [row if row["clip_id"] in check_ids else {**row, "split": "unselected"} for row in manifest]
    mealworm_manifest = [row if row["target"] in MEALWORM else {**row, "split": "unselected"} for row in manifest]
    for variant in "ABCD":
        folder = output / variant
        folder.mkdir(exist_ok=True)
        predictions = {split: read_predictions(current / variant / f"{split}_predictions.csv")
                       for split in ("validation", "test")}
        model, head = load_adapter(previous / variant / "adapter.pt")
        for split in ("validation", "test"):
            scores = predict(model, head, features, mealworm_manifest, split)
            save_predictions(folder / f"round1_{split}_predictions.csv", scores)
            scopes = {
                "white_rice_all_stages": [row for row in scores if row["material"] == RICE],
                "white_rice_adult": [row for row in scores if row["material"] == RICE and row["target"] == MEALWORM[0]],
                "white_rice_larvae": [row for row in scores if row["material"] == RICE and row["target"] == MEALWORM[1]],
                "other_grain_all_stages": [row for row in scores if row["material"] != RICE],
            }
            for scope, cohort in scopes.items():
                before = detection_stats(cohort, threshold)
                after = detection_stats([predictions[split][row["clip_id"]] for row in cohort], threshold)
                results.append({"variant": variant, "split": split, "scope": scope, "windows": len(cohort),
                                "round1_detected": before["tp"], "round2_detected": after["tp"],
                                "round1_mean_score": before["score_mean"], "round2_mean_score": after["score_mean"]})
        del model, head
        print(f"Scored the same mealworm windows with archived model {variant}", flush=True)

        model, head = load_adapter(current / variant / "adapter.pt")
        reloaded = predict(model, head, features, check_manifest, "test")
        difference = max(abs(row["score"] - predictions["test"][row["clip_id"]]["score"]) for row in reloaded)
        if difference > 1e-6 or len(reloaded) != len(check_ids):
            raise ValueError(f"Saved Round 2 weights failed score verification for {variant}: {difference}")
        reload_checks[variant] = {"scores_recomputed": len(reloaded), "maximum_absolute_score_difference": difference}
        del model, head
    write_json(current / "adapter_reload_check.json", reload_checks)
    write_json(output / "comparison.json", {"threshold": threshold, "results": results})
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
