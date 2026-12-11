"""Fit separate date-holdout models for material strata absent from the main test."""

import hashlib
import json

from prepare import ROOT, RICE, write_json

MAIN_RESULTS = ROOT / "four_group_results"
AUDIT = ROOT / "material_audit"
FOLDS = {
    "corn_oat_positives": {"2023-05-24", "2023-06-21", "2024-02-13"},
    "oat_wheat_controls": {"2023-11-01", "2024-02-12"},
    "rice_control_transfer": {"2023-10-23"},
}


def main():
    import numpy as np
    import torch
    from train import CHECKPOINT, counts, train_variant

    torch.set_num_threads(2)
    manifest = (ROOT / "manifest.json").read_bytes()
    source_rows = json.loads(manifest)
    base = json.loads((MAIN_RESULTS / "configuration.json").read_bytes())
    metadata = json.loads((ROOT / "fbank_metadata.json").read_bytes())
    features = np.load(ROOT / "fbank.npy", mmap_mode="r")
    with CHECKPOINT.open("rb") as checkpoint:
        checkpoint_sha256 = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    if (checkpoint_sha256 != base["checkpoint_sha256"] or base["manifest_sha256"] != hashlib.sha256(manifest).hexdigest()
            or len(source_rows) != len(features) or any(base[key] != metadata[key] for key in metadata)):
        raise ValueError("BEATs checkpoint, feature cache or manifest does not match the archived experiment")

    for name, days in FOLDS.items():
        destination = AUDIT / "holdout_models" / name
        destination.mkdir(parents=True, exist_ok=True)
        rows = []
        for row in source_rows:
            split = "unselected"
            if row["split"] == "train":
                split = "test" if row["date"] in days else "train"
            rows.append({**row, "split": split})
        train = [row for row in rows if row["split"] == "train"]
        test = [row for row in rows if row["split"] == "test"]
        if {row["date"] for row in train} & {row["date"] for row in test}:
            raise ValueError(f"The same date appears on both sides of {name}")
        config = {**base, "diagnostic": name, "held_out_original_train_dates": sorted(days),
                  "allow_other_grain_negative_only": name == "rice_control_transfer"}
        if config["allow_other_grain_negative_only"]:
            if any(row["material"] == RICE and row["label"] == 0 for row in train):
                raise ValueError("The transfer fold still contains a white-rice negative")
            config["mixed_negative_batch"] = "4 other-grain negatives; whole white-rice control day held out"
        metrics_path = destination / "metrics.json"
        if metrics_path.is_file() and (destination / "adapter.pt").is_file():
            if json.loads(metrics_path.read_bytes())["configuration"] != config:
                raise ValueError(f"Configuration changed for {name}")
            continue
        write_json(destination / "split_counts.json", {"train": counts(train), "test": counts(test)})
        print(f"{name}: hold out {', '.join(sorted(days))}; {len(test)} test clips", flush=True)
        train_variant("D", rows, features, config, destination)


if __name__ == "__main__":
    main()
