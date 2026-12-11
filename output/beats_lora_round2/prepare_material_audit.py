"""Verify selected corn controls against the release and prepare the overlapping-noise oatmeal cohort."""

import csv
import hashlib
import io
import json
import math
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from urllib.parse import quote
from zipfile import ZipFile, is_zipfile

from prepare import (DOWNLOAD, FRAME_BYTES, FRAMES, HEADER_BYTES, MEALWORM, RATE, ROOT, SECONDS, SMOKE,
                     check_header, download_source, fetch, list_ch4, read_pcm_range, write_json)

AUDIT = ROOT / "material_audit"
LOG = "aspids_log.csv"
OATMEAL_ADULT = ("Tenebrio molitor", "Oatmeal")
DATE = "2023-05-31"


def source_url(path):
    return DOWNLOAD + quote(path, safe="") + "?raw=true&datasetVersionNumber=2"


def release_log():
    raw = source_url(LOG)
    try:
        with fetch(raw, (0, 12961)) as response:
            content = response.read(512 * 1024)
    except OSError:
        curl = subprocess.run(["curl.exe", "--http1.1", "--retry", "2", "--retry-all-errors", "-fLsS", "--max-time", "15",
                               raw.replace("raw=true&", "")], capture_output=True, check=False, timeout=50)
        if curl.returncode:
            raise OSError("Online re-download of the v2 publisher CSV failed")
        content = curl.stdout
    if is_zipfile(io.BytesIO(content)):
        with ZipFile(io.BytesIO(content)) as zipped:
            content = zipped.read(LOG)
    if content != (SMOKE / LOG).read_bytes():
        raise ValueError("The versioned public log differs from the archived source labels")
    return content


def check_corn_source(rows):
    for attempt in range(4):
        try:
            first = rows[0]
            with fetch(source_url(first["source_path"]), (0, HEADER_BYTES - 1)) as response:
                check_header(response.read(HEADER_BYTES), first)
                resolved = response.geturl()
            for row in (first, rows[-1]):
                offset = HEADER_BYTES + row["source_frame"] * FRAME_BYTES
                pcm = read_pcm_range(resolved, offset, offset + FRAMES * FRAME_BYTES - 1, row, 1)
                if hashlib.sha256(pcm).hexdigest() != row["pcm_sha256"]:
                    raise ValueError(f"Changed source PCM for {row['clip_id']}")
            return {"source_path": first["source_path"], "matched_clip_ids": [first["clip_id"], rows[-1]["clip_id"]],
                    "source_rate_hz": RATE, "source_bit_depth": 24}
        except OSError:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def oatmeal_plan(log, official):
    event, = [(datetime.fromisoformat(row["start"]), datetime.fromisoformat(row["end"])) for row in log
              if (row["target"], row["material"]) == OATMEAL_ADULT]
    start, end = event
    overlap, = [row for row in log if row["target"] == "Talking" and
                datetime.fromisoformat(row["start"]) <= start and datetime.fromisoformat(row["end"]) >= end]
    if start.date().isoformat() != DATE or any(row["date"] == DATE and row["split"] == "train" for row in official):
        raise ValueError("The oatmeal cohort is not a held-out recording day")

    parent, = [name for name in list_ch4() if name.startswith(DATE.replace("-", "_"))]
    blocks = list_ch4()[parent]
    if sorted(blocks) != list(range(1, len(blocks) + 1)):
        raise ValueError("Missing Ch4 source block for oatmeal")
    block_start = datetime.strptime(parent.split("_t")[0], "%Y_%m_%d_%H_%M_%S.%f")
    by_source = []
    for _, item in sorted(blocks.items()):
        frames = (item["bytes"] - HEADER_BYTES) // FRAME_BYTES
        block_end = block_start + timedelta(seconds=frames / RATE)
        offset = max(0, math.ceil((start + timedelta(seconds=1) - block_start).total_seconds() * RATE))
        stop = min(frames, math.floor((end - timedelta(seconds=1) - block_start).total_seconds() * RATE))
        cohort = []
        for frame in range(offset, stop - FRAMES + 1, FRAMES):
            clip_id = hashlib.sha256(f"{item['name']}:{frame}".encode()).hexdigest()[:20]
            timecode = block_start + timedelta(seconds=frame / RATE)
            cohort.append({"clip_id": clip_id, "date": DATE, "split": "test", "parent": parent,
                           "source_path": item["name"], "source_bytes": item["bytes"], "source_frames": frames,
                           "source_frame": frame, "clip_frames": FRAMES, "timestamp": timecode.isoformat(),
                           "label_start": start.isoformat(), "label_end": end.isoformat(), "channel": 4,
                           "material": OATMEAL_ADULT[1], "target": MEALWORM[0], "label": 1,
                           "label_evidence": "interval_presence_with_overlapping_talking"})
        if cohort:
            by_source.append(cohort)
        block_start = block_end
    return by_source, overlap


def main():
    AUDIT.mkdir(exist_ok=True)
    source_log = (SMOKE / LOG).read_bytes()
    try:
        content = release_log()
        log_byte_match = True
    except (OSError, subprocess.TimeoutExpired):
        content = source_log
        log_byte_match = None
        print("Could not re-download the v2 log; using the original archived publisher CSV", flush=True)
    log = list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))
    controls = [row for row in log if row["target"] == "No Insects" and row["material"] == "Corn Flakes"]
    official = json.loads((ROOT / "manifest.json").read_bytes())
    sources = defaultdict(list)
    for row in official:
        if row["split"] == "test" and row["label"] == 0 and row["material"] == "Corn Flakes":
            if not any(datetime.fromisoformat(control["start"]) <= datetime.fromisoformat(row["timestamp"]) and
                       datetime.fromisoformat(row["timestamp"]) + timedelta(seconds=SECONDS) <=
                       datetime.fromisoformat(control["end"]) for control in controls):
                raise ValueError(f"Corn control outside publisher log: {row['clip_id']}")
            sources[row["source_path"]].append(row)
    matches = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(check_corn_source, rows): path for path, rows in sources.items()}
        for future, path in futures.items():
            try:
                matches.append(future.result())
            except OSError:
                matches.append({"source_path": path, "matched_clip_ids": [], "online_redownload_unavailable": True})
    write_json(AUDIT / "official_corn_verification.json", {"official_log_sha256": hashlib.sha256(content).hexdigest(),
               "log_byte_match": log_byte_match, "controls": controls, "held_out_clip_count": sum(map(len, sources.values())),
               "sampled_pcm_matches": matches})
    print(f"Checked corn windows against the publisher CSV; matched {sum(len(row['matched_clip_ids']) for row in matches)} re-downloaded PCM windows", flush=True)

    plan, overlap = oatmeal_plan(log, official)
    with ThreadPoolExecutor(max_workers=6) as pool:
        oatmeal = [clip for group in pool.map(download_source, plan) for clip in group]
    if not oatmeal:
        raise ValueError("No oatmeal adult windows in the held-out recording")
    train_digests = {row["pcm_sha256"] for row in official if row["split"] == "train"}
    oatmeal = list({row["pcm_sha256"]: row for row in oatmeal if row["pcm_sha256"] not in train_digests}.values())
    write_json(AUDIT / "oatmeal_overlapping_talking.json", {"overlapping_log_row": overlap, "clips": oatmeal})
    print(f"Prepared {len(oatmeal)} separate oatmeal windows with overlapping talking metadata", flush=True)


if __name__ == "__main__":
    main()
