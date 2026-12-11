"""Rerun archived adapters directly from PCM for corn and the separate noisy oatmeal cohort."""

import csv
import json

import numpy as np
import torch
from torchaudio.transforms import Resample

from evaluate_previous_on_mealworm import load_adapter, read_predictions
from prepare import RATE, ROOT, write_json
from run_material_holdouts import AUDIT
from train import DEVICE, backbone, detection_stats, predict, read_audio, save_predictions

RESULTS = ROOT / "four_group_results"


def main():
    torch.set_num_threads(2)
    archived = json.loads((ROOT / "manifest.json").read_bytes())
    corn_ids = [i for i, row in enumerate(archived) if row["split"] == "test" and
                row["material"] == "Corn Flakes" and row["label"] == 0]
    corn = [archived[i] for i in corn_ids]
    oatmeal_path = AUDIT / "oatmeal_overlapping_talking.json"
    oatmeal = json.loads(oatmeal_path.read_bytes())["clips"] if oatmeal_path.is_file() else []
    corpus = corn + oatmeal
    features = []
    model = backbone()
    resample = Resample(RATE, 16_000).to(DEVICE)
    with torch.inference_mode():
        for start in range(0, len(corpus), 24):
            waveforms = np.stack([read_audio(row) for row in corpus[start:start + 24]])
            signal = resample(torch.from_numpy(waveforms).to(DEVICE))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                features.append(model.preprocess(signal).float().cpu().numpy())
    features = np.concatenate(features)
    del model, resample
    cache = np.load(ROOT / "fbank.npy", mmap_mode="r")
    expected_features = cache[corn_ids]
    np.testing.assert_allclose(features[:len(corn)], expected_features, rtol=1e-5, atol=1e-6)

    results = []
    for variant in "ABCD":
        model, head = load_adapter(RESULTS / variant / "adapter.pt")
        corn_scores = predict(model, head, features[:len(corn)], corn, "test")
        expected = read_predictions(RESULTS / variant / "test_predictions.csv")
        delta = max(abs(row["score"] - expected[row["clip_id"]]["score"]) for row in corn_scores)
        if any((row["score"] >= 0.5) != (expected[row["clip_id"]]["score"] >= 0.5) for row in corn_scores):
            raise ValueError(f"The raw-audio rerun changed corn decisions for {variant}")
        save_predictions(AUDIT / f"{variant}_corn_raw_rescore.csv", corn_scores)
        value = {"variant": variant, "corn_raw_rescore": detection_stats(corn_scores, 0.5),
                 "corn_max_abs_score_difference_vs_archive": delta}
        if oatmeal:
            oatmeal_scores = predict(model, head, features[len(corn):], oatmeal, "test")
            save_predictions(AUDIT / f"{variant}_oatmeal_adult_overlapping_talking.csv", oatmeal_scores)
            value["oatmeal_adult_overlapping_talking"] = detection_stats(oatmeal_scores, 0.5)
        results.append(value)
        del model, head
        print(f"{variant}: reproduced all {len(corn)} corn decisions; scored {len(oatmeal)} oatmeal windows", flush=True)

    write_json(AUDIT / "raw_rescore_summary.json", {"threshold": 0.5, "variants": results, "corn_pcm_hashes_verified": len(corn),
               "corn_recording_prefixes": len({row["parent"] for row in corn}),
               "corn_features_max_abs_difference": float(np.max(abs(features[:len(corn)] - expected_features)))})
    if oatmeal:
        with (AUDIT / "noisy_oatmeal_adult.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["variant", "detected", "weak_label_windows", "date", "overlapping_source_log"])
            for value in results:
                metric = value["oatmeal_adult_overlapping_talking"]
                writer.writerow([value["variant"], metric["tp"], metric["positive"], oatmeal[0]["date"], "Talking"])


if __name__ == "__main__":
    main()
