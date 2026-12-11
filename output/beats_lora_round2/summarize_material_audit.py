"""Tabulate recall by insect and grain, and false positives by grain, at threshold 0.50."""

import csv
import json
from collections import Counter
from statistics import median

from prepare import MATERIALS, ROOT, TAXA, write_json
from run_material_holdouts import AUDIT, FOLDS

RESULTS = ROOT / "four_group_results"


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def result(source, variant, phase, material, target, rows):
    positive_group = target != "No Insects"
    selected = [row for row in rows if row["material"] == material and row["target"] == target]
    scores = [float(row["score"]) for row in selected]
    count = sum(score >= 0.5 for score in scores)
    return {"source": source, "variant": variant, "phase": phase, "material": material, "target": target,
            "metric": "recall" if positive_group else "false_positive_rate", "count": count, "windows": len(scores),
            "rate": count / len(scores) if scores else None, "recording_days": len({row["date"] for row in selected}),
            "parents": len({row["parent"] for row in selected}),
            "dates": "|".join(sorted({row["date"] for row in selected})),
            "score_min": min(scores) if scores else None, "score_median": median(scores) if scores else None,
            "score_max": max(scores) if scores else None}


def main():
    AUDIT.mkdir(exist_ok=True)
    manifest = {row["clip_id"]: row for row in json.loads((ROOT / "manifest.json").read_bytes())}
    fixed = []
    exposures = []
    for variant in "ABCD":
        for split in ("test", "validation"):
            rows = read_table(RESULTS / variant / f"{split}_predictions.csv")
            expected_ids = {clip_id for clip_id, row in manifest.items() if row["split"] == split}
            if len(rows) != len(expected_ids) or {row["clip_id"] for row in rows} != expected_ids:
                raise ValueError(f"Wrong archived split in group {variant}: {split}")
            if any(any(row[key] != str(manifest[row["clip_id"]][key])
                       for key in ("material", "label", "target", "date", "parent")) for row in rows):
                raise ValueError(f"Prediction labels in {variant}/{split} differ from the audit manifest")
            fixed.extend(result("round2_original", variant, split, material, target, rows)
                         for material in MATERIALS for target in (*TAXA, "No Insects"))
        for row in read_table(RESULTS / variant / "training_exposure.csv"):
            draws = int(row["draws"])
            if draws:
                exposures.append((variant, manifest[row["clip_id"]]["material"], manifest[row["clip_id"]]["label"], draws))
    table(AUDIT / "fixed_split_by_material_species.csv", fixed)
    unique = Counter((variant, material, label) for variant, material, label, _ in exposures)
    draws = Counter()
    for variant, material, label, count in exposures:
        draws[variant, material, label] += count
    table(AUDIT / "training_exposure_by_material_label.csv",
          [{"variant": variant, "material": material, "label": label, "unique_windows": unique[variant, material, label],
            "training_draws": draws[variant, material, label]} for variant in "ABCD" for material in MATERIALS for label in (0, 1)])

    supplemental = []
    for fold, days in FOLDS.items():
        folder = AUDIT / "holdout_models" / fold
        if not (folder / "metrics.json").is_file():
            continue
        rows = read_table(folder / "test_predictions.csv")
        expected = {clip_id for clip_id, row in manifest.items() if row["split"] == "train" and row["date"] in days}
        if len(rows) != len(expected) or {row["clip_id"] for row in rows} != expected:
            raise ValueError(f"Incorrect held-out windows in {fold}")
        training = read_table(folder / "training_exposure.csv")
        if any(manifest[row["clip_id"]]["date"] in days or manifest[row["clip_id"]]["split"] != "train" for row in training):
            raise ValueError(f"Holdout leakage in {fold}")
        supplemental.extend(result(fold, "D-style", "test", material, target, rows)
                            for material in MATERIALS for target in (*TAXA, "No Insects"))
    if supplemental:
        table(AUDIT / "supplemental_holdout_by_material_species.csv", supplemental)

    corn = [row for row in fixed if row["phase"] == "test" and row["material"] == "Corn Flakes" and row["target"] == "No Insects"]
    write_json(AUDIT / "corn_score_summary.json", corn)
    print(f"Saved {len(fixed)} archived metric rows and {len(supplemental)} supplementary metric rows.", flush=True)


if __name__ == "__main__":
    main()
