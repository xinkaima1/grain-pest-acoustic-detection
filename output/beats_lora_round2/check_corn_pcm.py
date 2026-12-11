"""Audit the source interval, stored PCM and prediction rows of the held-out corn controls."""

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta
from statistics import median

from prepare import FRAME_BYTES, ROOT, SECONDS, SMOKE, write_json
from run_material_holdouts import AUDIT


def main():
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    rows = [row for row in manifest if row["split"] == "test" and row["label"] == 0 and row["material"] == "Corn Flakes"]
    with (SMOKE / "aspids_log.csv").open(encoding="utf-8-sig", newline="") as stream:
        entries = [(datetime.fromisoformat(row["start"]), datetime.fromisoformat(row["end"]), row)
                   for row in csv.DictReader(stream)]
    for row in rows:
        first = datetime.fromisoformat(row["timestamp"])
        end = first + timedelta(seconds=SECONDS)
        overlap = [entry for start, stop, entry in entries if start < end and first < stop]
        if len(overlap) != 1 or (overlap[0]["target"], overlap[0]["material"], overlap[0]["noise"]) != (
                "No Insects", "Corn Flakes", "Silence"):
            raise ValueError(f"Incorrect or overlapping publisher labels for {row['clip_id']}")
        offset = row["pcm_offset_bytes"]
        size = row["clip_frames"] * FRAME_BYTES
        with (ROOT / row["pcm_path"]).open("rb") as stream:
            stream.seek(offset)
            data = stream.read(size)
        if len(data) != size or hashlib.sha256(data).hexdigest() != row["pcm_sha256"]:
            raise ValueError(f"Incorrect archived audio bytes: {row['clip_id']}")
    if len(rows) != len({row["pcm_sha256"] for row in rows}):
        raise ValueError("Duplicate PCM among the corn controls")
    ids = {row["clip_id"] for row in rows}
    predictions = {}
    folders = {"round1": ROOT.parent / "beats_lora_comparison", "round2": ROOT}
    for round_name, folder in folders.items():
        scores = {}
        predictions[round_name] = scores
        for variant in "ABCD":
            path = folder / "four_group_results" / variant / "test_predictions.csv"
            with path.open(encoding="utf-8-sig", newline="") as stream:
                values = {row["clip_id"]: float(row["score"]) for row in csv.DictReader(stream)
                          if row["label"] == "0" and row["material"] == "Corn Flakes" and row["clip_id"] in ids}
            if set(values) != ids:
                raise ValueError(f"Missing controls in {round_name}/{variant}")
            corn = list(values.values())
            scores[variant] = {"n": len(corn), "fp_at_0.5": sum(score >= 0.5 for score in corn),
                               "fp_at_0.99": sum(score >= 0.99 for score in corn),
                               "min_score": min(corn), "median_score": median(corn), "max_score": max(corn)}
    write_json(AUDIT / "corn_pcm_and_scoring_audit.json", {"local_pcm_sha256_matches": len(rows),
               "distinct_pcm_windows": len({row["pcm_sha256"] for row in rows}),
               "wav_file_windows": dict(Counter(row["source_path"] for row in rows)),
               "recording_prefixes": len({row["parent"] for row in rows}), "predictions_recounted": predictions})
    print(f"Verified {len(rows)} unique PCM windows, publisher label intervals, and both rounds of stored model scores.")


if __name__ == "__main__":
    main()
