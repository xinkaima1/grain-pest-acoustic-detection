"""Prepare a small, weakly labeled white-rice Ch4 set from the public A-SPID listing."""

import csv
import io
import json
import re
import struct
import time
import wave
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DATASET = "dkadyrov/stored-product-insect-database-spidb-aspids"
API = "https://www.kaggle.com/api/v1/datasets"
TARGETS = {"No Insects": 0, "Tribolium confusum": 1, "Callosobruchus maculatus": 1}
CLIP_SECONDS = 10
SAMPLE_RATE = 24_000
FRAME_BYTES = 3
PATH_PATTERN = re.compile(
    r"/(\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}(?:\.\d+)?_t\d+)/[^/]*_Ch4_(\d+)\.wav$"
)


def fetch(url, extra_headers=None):
    headers = {"User-Agent": "BEATs-ASPID-smoke/1.0"}
    headers.update(extra_headers or {})
    for attempt in range(3):
        try:
            return urlopen(Request(url, headers=headers), timeout=22)
        except OSError:
            if attempt >= 2:
                raise
            time.sleep(attempt + 0.5)


def first_clip_candidates(items, labels, noise):
    chosen = defaultdict(list)
    seen = set()
    for item in items:
        path = item["name"]
        match = PATH_PATTERN.search(path)
        if match is None or int(match[2]) != 1:
            continue
        parent = match[1]
        if parent in seen:
            continue
        timestamp = parent.split("_t")[0]
        fmt = "%Y_%m_%d_%H_%M_%S.%f" if "." in timestamp else "%Y_%m_%d_%H_%M_%S"
        start = datetime.strptime(timestamp, fmt)
        # Exclude blocks whose source clock requires a published correction.
        if start < datetime(2023, 5, 24):
            continue
        available = (item["totalBytes"] - 44) // FRAME_BYTES
        for row, begin, end in labels.get(start.date(), []):
            low = max(begin + timedelta(seconds=3), start + timedelta(seconds=1))
            last = low + timedelta(seconds=CLIP_SECONDS)
            offset_frame = round((low - start).total_seconds() * SAMPLE_RATE)
            if last > end or offset_frame + CLIP_SECONDS * SAMPLE_RATE > available:
                continue
            if any(a < last and b > low for a, b in noise.get(start.date(), [])):
                continue
            target = row["target"]
            chosen[target].append({
                "target": target,
                "label": TARGETS[target],
                "material": "Rice",
                "channel": 4,
                "parent": parent,
                "source_path": path,
                "timestamp": low.isoformat(),
                "frames_offset": offset_frame,
                "duration_seconds": CLIP_SECONDS,
                "label_source": "ASPID CSV interval; weak insect-presence label" if TARGETS[target] else "ASPID CSV confirmed No Insects",
                "label_interval": [row["start"], row["end"]],
            })
            seen.add(parent)
            break
    return chosen


def check_header(header):
    assert header[:4] == b"RIFF" and header[8:16] == b"WAVEfmt " and header[36:40] == b"data"
    form, channels, rate, _, block, bits = struct.unpack_from("<HHIIHH", header, 20)
    assert (form, channels, rate, block, bits) == (1, 1, SAMPLE_RATE, FRAME_BYTES, 24)


def download_crop(record):
    path = record["source_path"]
    api_url = f"{API}/download/{DATASET}/{quote(path, safe='')}?raw=true&datasetVersionNumber=2"
    start_byte = 44 + record["frames_offset"] * FRAME_BYTES
    nbytes = CLIP_SECONDS * SAMPLE_RATE * FRAME_BYTES
    final_byte = start_byte + nbytes - 1
    with fetch(api_url, {"Range": "bytes=0-43"}) as response:
        header = response.read(44)
        if header.startswith(b"PK\x03\x04"):
            with fetch(api_url) as full_response, ZipFile(io.BytesIO(full_response.read())) as zipped:
                matches = [name for name in zipped.namelist() if PurePosixPath(name).name == PurePosixPath(path).name]
                if len(matches) != 1:
                    raise ValueError(f"cannot identify the intended WAV in the downloaded archive: {path}")
                with wave.open(io.BytesIO(zipped.read(matches[0])), "rb") as file:
                    assert (file.getnchannels(), file.getsampwidth(), file.getframerate()) == (1, FRAME_BYTES, SAMPLE_RATE)
                    file.setpos(record["frames_offset"])
                    pcm = file.readframes(CLIP_SECONDS * SAMPLE_RATE)
                if len(pcm) != nbytes:
                    raise ValueError(f"incomplete PCM data from {path}")
                return pcm
        if not header.startswith(b"RIFF"):
            raise ValueError(f"expected WAV from {path}, got {response.status} {response.headers.get('Content-Type')}: {header!r}")
    check_header(header)
    with fetch(api_url, {"Range": f"bytes={start_byte}-{final_byte}"}) as response:
        if response.status == 206:
            expected = f"bytes {start_byte}-{final_byte}/"
            if not response.headers.get("Content-Range", "").startswith(expected):
                raise ValueError(f"unexpected range: {response.headers.get('Content-Range')}")
            pcm = response.read(nbytes)
        else:
            whole = response.read(final_byte + 1)
            check_header(whole[:44])
            pcm = whole[start_byte:final_byte + 1]
    if len(pcm) != nbytes:
        raise ValueError(f"incomplete PCM data from {path}")
    return pcm


def select_examples():
    labels = defaultdict(list)
    noise = defaultdict(list)
    with (ROOT / "aspids_log.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            begin, end = datetime.fromisoformat(row["start"]), datetime.fromisoformat(row["end"])
            if row["noise"] not in ("Silence", "") or row["target"] == "Talking":
                noise[begin.date()].append((begin, end))
            if row["target"] in TARGETS and row["material"] == "Rice" and row["noise"] == "Silence":
                labels[begin.date()].append((row, begin, end))
    state = json.loads((ROOT / "first_listing.json").read_bytes())
    all_files = []
    for page in range(100):
        all_files.extend(state["datasetFiles"])
        chosen = first_clip_candidates(all_files, labels, noise)
        if page % 9 == 0:
            print("ASPID list page", page + 1, "files", len(all_files), {k: len(v) for k, v in chosen.items()}, flush=True)
        if all(len(chosen[target]) >= 2 for target in TARGETS):
            break
        token = state.get("nextPageToken")
        if not token:
            break
        params = urlencode({"pageToken": token, "pageSize": 200})
        with fetch(f"{API}/list/{DATASET}?{params}") as response:
            state = json.load(response)
    if any(len(chosen[target]) < 2 for target in TARGETS):
        raise RuntimeError(f"not enough white-rice Ch4 candidates: { {k: len(v) for k,v in chosen.items()} }")
    return [record for target in TARGETS for record in chosen[target][:2]]


def main():
    candidate_path = ROOT / "candidates.json"
    if candidate_path.is_file():
        candidates = json.loads(candidate_path.read_text(encoding="utf-8"))
    else:
        candidates = select_examples()
        candidate_path.write_text(json.dumps(candidates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    clips = ROOT / "clips"
    clips.mkdir(exist_ok=True)
    manifest = []
    for record in candidates:
        pcm = download_crop(record)
        crop = clips / f"clip_{len(manifest):02}.wav"
        with wave.open(str(crop), "wb") as file:
            file.setparams((1, FRAME_BYTES, SAMPLE_RATE, CLIP_SECONDS * SAMPLE_RATE, "NONE", "not compressed"))
            file.writeframes(pcm)
        record["clip"] = crop.relative_to(ROOT).as_posix()
        manifest.append(record)
        print(record["clip"], record["target"], record["timestamp"], record["parent"], flush=True)
    manifest_path = ROOT / "clips.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("ready", len(manifest), "original parent IDs:", len({x['parent'] for x in manifest}), flush=True)


if __name__ == "__main__":
    main()
