"""Compare both rounds on the exact same held-out PCM, using each saved LoRA model's score."""

import csv
import json

from prepare import MEALWORM, ORIGINAL_TAXA, PREVIOUS, RICE, ROOT, write_json

RESULTS = "four_group_results"


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {row["clip_id"]: row for row in csv.DictReader(stream)}


def rows_by_id(folder):
    return {row["clip_id"]: row for row in json.loads((folder / "manifest.json").read_bytes())}


def matches(split, key, row):
    if row["split"] != split:
        return False
    if key == "corn_flakes_negative":
        return row["material"] == "Corn Flakes" and row["label"] == 0
    if key == "wheat_positive":
        return row["material"] == "Wheat Groats" and row["target"] in ORIGINAL_TAXA
    return row["material"] == RICE and row["target"] in ORIGINAL_TAXA


def compare():
    previous_manifest, new_manifest = rows_by_id(PREVIOUS), rows_by_id(ROOT)
    if any(row["material"] == "Flour" for row in new_manifest.values()):
        raise ValueError("Flour is present in the new experiment")
    if not all(any(row["target"] == stage for row in new_manifest.values()) for stage in MEALWORM):
        raise ValueError("Missing a mealworm life stage")
    common = {}
    for clip_id, old in previous_manifest.items():
        new = new_manifest.get(clip_id)
        identity = ("pcm_sha256", "split", "date", "target", "label", "material", "source_path", "source_frame")
        if new is not None and all(old[field] == new[field] for field in identity):
            common[clip_id] = new

    subsets = (("validation", "white_rice_original_species"), ("test", "white_rice_original_species"),
               ("test", "wheat_positive"), ("test", "corn_flakes_negative"))
    base = PREVIOUS / RESULTS
    round2 = ROOT / RESULTS
    if any(json.loads((folder / "configuration.json").read_bytes())["threshold"] != 0.5 for folder in (base, round2)):
        raise ValueError("The rounds do not use the expected shared threshold")
    table, scope_details = [], []
    for split, key in subsets:
        ids = [clip for clip, row in common.items() if matches(split, key, row)]
        if not ids:
            raise ValueError(f"No matched data for {split} / {key}")
        scope_details.append({"split": split, "scope": key, "days": sorted({common[clip]["date"] for clip in ids}), "clip_ids": ids})
        for variant in "ABCD":
            previous = read_table(base / variant / f"{split}_predictions.csv")
            recent = read_table(round2 / variant / f"{split}_predictions.csv")
            pairs = [(float(previous[clip]["score"]) >= 0.5, float(recent[clip]["score"]) >= 0.5) for clip in ids]
            table.append({"variant": variant, "split": split, "scope": key, "windows": len(ids),
                          "metric": "false_alarms" if key == "corn_flakes_negative" else "detected_positives",
                          "round1": sum(first for first, _ in pairs), "round2": sum(second for _, second in pairs),
                          "positive_to_negative": sum(first and not second for first, second in pairs),
                          "negative_to_positive": sum(second and not first for first, second in pairs)})
    write_json(round2 / "matched_clip_comparison.json", {"threshold": 0.5, "results": table, "subsets": scope_details})
    with (round2 / "matched_clip_comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"Compared {len(scope_details)} matched subsets across both rounds and all four models.")


if __name__ == "__main__":
    compare()
