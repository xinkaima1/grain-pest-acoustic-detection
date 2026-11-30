"""Audit the sample exposure, split boundaries and metrics saved by the four runs."""

import csv
import hashlib
import json
from collections import Counter, defaultdict

from prepare import RICE, ROOT, TAXA, write_json

RESULTS = ROOT / "four_group_results"
MIXING = {"A": (0, 0), "B": (1, 0), "C": (0, 2), "D": (1, 2)}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify():
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    by_clip = {row["clip_id"]: row for row in manifest}
    assert len(by_clip) == len({row["pcm_sha256"] for row in manifest}) == len(manifest)
    for key in ("source_path", "parent", "date"):
        groups = defaultdict(set)
        for row in manifest:
            groups[row[key]].add(row["split"])
        assert all(len(splits) == 1 for splits in groups.values()), key

    configuration = json.loads((RESULTS / "configuration.json").read_bytes())
    assert digest(ROOT / "manifest.json") == configuration["manifest_sha256"]
    audit = {"configuration_sha256": digest(RESULTS / "configuration.json"), "variants": {}}
    for variant, expected_other in MIXING.items():
        folder = RESULTS / variant
        metrics = json.loads((folder / "metrics.json").read_bytes())
        assert metrics["configuration"] == configuration
        exposure = Counter()
        with (folder / "steps.jsonl").open(encoding="utf-8") as log:
            for step, line in enumerate(log, 1):
                update = json.loads(line)
                assert update["step"] == step
                assert len(update["clip_ids"]) == len(set(update["clip_ids"])) == configuration["batch_size"]
                exposure.update(update["clip_ids"])
                rows = [by_clip[clip_id] for clip_id in update["clip_ids"]]
                assert all(row["split"] == "train" for row in rows)
                assert [sum(row["label"] == label for row in rows) for label in (0, 1)] == [4, 4]
                assert tuple(sum(row["label"] == label and row["material"] != RICE for row in rows)
                             for label in (0, 1)) == expected_other
        assert step == configuration["steps"]
        exposure_table = {row["clip_id"]: int(row["draws"]) for row in read_csv(folder / "training_exposure.csv")}
        assert len(exposure) == metrics["train_seen"]["clips"]
        assert sum(exposure.values()) == metrics["train_draws"]
        assert dict(exposure) == {clip_id: count for clip_id, count in exposure_table.items() if count}
        allowed = {row["clip_id"] for row in manifest if row["split"] == "train" and
                   (row["material"] == RICE or expected_other[row["label"]])}
        assert set(exposure_table) == allowed
        assert len(allowed) == metrics["train_available"]["clips"]

        for split in ("validation", "test"):
            predictions = read_csv(folder / f"{split}_predictions.csv")
            expected_ids = [row["clip_id"] for row in manifest if row["split"] == split]
            assert [row["clip_id"] for row in predictions] == expected_ids
            for row in predictions:
                stored = by_clip[row["clip_id"]]
                assert all(row[key] == str(stored[key]) for key in ("split", "date", "parent", "label", "target", "material"))
                assert 0 <= float(row["score"]) <= 1
            white = [row for row in predictions if row["material"] == RICE]
            scopes = {"white_rice": white,
                      "other_grain": [row for row in predictions if row["material"] != RICE],
                      **{f"white_rice/{taxon}": [row for row in white if row["target"] == taxon] for taxon in TAXA}}
            for scope, subset in scopes.items():
                cut = configuration["threshold"]
                for label, total_key, detected_key in (("1", "positive", "tp"), ("0", "negative", "fp")):
                    cohort = [row for row in subset if row["label"] == label]
                    assert len(cohort) == metrics[split][scope][total_key]
                    assert sum(float(row["score"]) >= cut for row in cohort) == metrics[split][scope][detected_key]

        per_day = {scope.rsplit("/", 1)[1]: data for scope, data in metrics["test"].items()
                   if scope.startswith(f"material_day/{RICE}/")}
        recalls = [value["recall"] for value in per_day.values() if value["recall"] is not None]
        audit["variants"][variant] = {"adapter_sha256": digest(folder / "adapter.pt"),
                                      "test_rice_by_day": per_day,
                                      "test_rice_mean_recall_across_days": sum(recalls) / len(recalls)}
    write_json(RESULTS / "verification.json", audit)
    print(f"Checked {len(manifest)} clips, {len(MIXING)} saved adapters and four sets of predictions and step logs.")


if __name__ == "__main__":
    verify()
