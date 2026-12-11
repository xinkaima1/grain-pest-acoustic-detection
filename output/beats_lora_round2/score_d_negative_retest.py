"""Score confirmed no-insect recordings with the unchanged, archived Round 2 D adapter."""

import csv
import hashlib
import json
from collections import defaultdict

import numpy as np
import torch
from torchaudio.transforms import Resample

from evaluate_previous_on_mealworm import load_adapter, read_predictions
from prepare import PREVIOUS, RATE, ROOT, SECONDS, write_json
from prepare_d_negative_retest import RETEST
from train import CHECKPOINT, DEVICE, detection_stats, predict, read_audio

RESULTS = ROOT / "four_group_results" / "D"


def negative_cohorts():
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    trained_days = {row["date"] for row in manifest if row["split"] == "train"}
    with (RESULTS / "training_exposure.csv").open(encoding="utf-8-sig", newline="") as stream:
        exposure = {row["clip_id"]: int(row["draws"]) for row in csv.DictReader(stream)}
    tests = []
    for row in manifest:
        if row["label"] != 0:
            continue
        if row["date"] not in trained_days:
            scope = "independent_in_scope"
        elif exposure.get(row["clip_id"], 0):
            scope = "training_seen"
        else:
            scope = "training_day_unseen_window"
        tests.append({**row, "archived_split": row["split"], "split": "test", "cohort": scope,
                      "training_draws": exposure.get(row["clip_id"], 0)})
    previous = json.loads((PREVIOUS / "manifest.json").read_bytes())
    for row in previous:
        if row["label"] == 0 and row["material"] == "Flour" and row["date"] not in trained_days:
            tests.append({**row, "pcm_path": f"../{PREVIOUS.name}/{row['pcm_path']}", "archived_split": "round1_test",
                          "split": "test", "cohort": "independent_out_of_scope", "training_draws": 0})
    wet_path = RETEST / "wet_rice_independent_manifest.json"
    wet = json.loads(wet_path.read_bytes())["clips"] if wet_path.is_file() else []
    for row in wet:
        if row["date"] in trained_days or row["label"] != 0:
            raise ValueError("The supplemental wet-rice control does not meet date and label requirements")
        tests.append({**row, "archived_split": "new_control", "cohort": "independent_out_of_scope", "training_draws": 0})
    if len(tests) != len({row["clip_id"] for row in tests}) or len(tests) != len({row["pcm_sha256"] for row in tests}):
        raise ValueError("Repeated evaluation PCM or window ID")
    return tests


def main():
    RETEST.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    rows = negative_cohorts()
    metrics = json.loads((RESULTS / "metrics.json").read_bytes())
    threshold = metrics["configuration"]["threshold"]
    with CHECKPOINT.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != metrics["configuration"]["checkpoint_sha256"]:
            raise ValueError("Wrong base checkpoint for archived D")
    model, head = load_adapter(RESULTS / "adapter.pt")
    resample = Resample(RATE, metrics["configuration"]["input_hz"]).to(DEVICE)
    features = []
    with torch.inference_mode():
        for start in range(0, len(rows), 24):
            signals = np.stack([read_audio(row) for row in rows[start:start + 24]])
            resampled = resample(torch.from_numpy(signals).to(DEVICE))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                features.append(model.preprocess(resampled).float().cpu().numpy())
    features = np.concatenate(features)
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    by_clip = {row["clip_id"]: index for index, row in enumerate(manifest)}
    original_pairs = [(index, by_clip[row["clip_id"]]) for index, row in enumerate(rows) if row["clip_id"] in by_clip]
    current_ids, archived_ids = map(list, zip(*original_pairs))
    cached = np.load(ROOT / "fbank.npy", mmap_mode="r")[archived_ids]
    np.testing.assert_allclose(features[current_ids], cached, rtol=1e-5, atol=1e-6)
    predictions = predict(model, head, features, rows, "test")
    archived = read_predictions(RESULTS / "test_predictions.csv")
    original = [row for row in predictions if row["cohort"] == "independent_in_scope"]
    changed = [row["clip_id"] for row in original
               if (row["score"] >= threshold) != (archived[row["clip_id"]]["score"] >= threshold)]
    if changed:
        raise ValueError(f"The raw-audio rerun changed archived D decisions: {changed}")

    fields = ("clip_id", "cohort", "archived_split", "material", "date", "parent", "timestamp", "source_path",
              "source_frame", "pcm_sha256", "label", "training_draws", "score")
    with (RETEST / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(predictions)

    scopes = defaultdict(list)
    for row in predictions:
        scopes[row["cohort"], row["material"]].append(row)
    summaries = []
    for (cohort, material), items in sorted(scopes.items()):
        report = detection_stats(items, threshold)
        summaries.append({"cohort": cohort, "material": material, "windows": len(items), "false_positives": report["fp"],
                          "false_positive_rate": report["false_positive_rate"], "recording_dates": len({row["date"] for row in items}),
                          "recording_prefixes": len({row["parent"] for row in items}), "minutes": len(items) * SECONDS / 60,
                          "minimum_score": min(row["score"] for row in items), "maximum_score": max(row["score"] for row in items)})
        print(f"{cohort} | {material}: {report['fp']}/{len(items)} false positives", flush=True)
    write_json(RETEST / "summary.json", {"variant": "round2_D", "threshold": threshold, "summaries": summaries,
               "archived_held_out_decisions_reproduced": len(original), "pcm_hashes_verified": len(rows),
               "round2_cached_feature_matches": len(original_pairs)})
    with (RETEST / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    main()
