"""Join A-SPID v2 logs and Ch4 files, then cache the audio ranges used by the split."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import shutil
import struct
import time
import wave
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
SMOKE = ROOT.parent / "beats_lora_smoke"
PREVIOUS = ROOT.parent / "beats_lora_comparison"
DATASET = "dkadyrov/stored-product-insect-database-spidb-aspids"
DOWNLOAD = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}/"
RATE = 24_000
FRAME_BYTES = 3
HEADER_BYTES = 44
SECONDS = 10
FRAMES = RATE * SECONDS
RICE = "Rice"
MATERIALS = (RICE, "Wheat Groats", "Oatmeal", "Corn Flakes")
ORIGINAL_TAXA = ("Tribolium confusum", "Callosobruchus maculatus")
MEALWORM = ("Tenebrio molitor", "Tenebrio molitor larvae")
TAXA = (*ORIGINAL_TAXA, *MEALWORM)
NEGATIVE = "No Insects"
VALIDATION_DAYS = {"2023-05-30", "2023-06-14"}
TEST_DAYS = {"2023-05-31", "2023-06-28", "2023-10-06", "2023-10-25"}
FILE = re.compile(r"/(\d{4}(?:_\d{2}){5}(?:\.\d+)?_t\d+)_Ch4_(\d+)\.wav$")


def write_json(path, value):
    pending = path.with_suffix(path.suffix + ".partial")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def split_for(day):
    if day in VALIDATION_DAYS:
        return "validation"
    if day in TEST_DAYS:
        return "test"
    return "train"


def list_ch4():
    recordings = defaultdict(dict)
    for entry in json.loads((ROOT / "file_listing_v2.json").read_bytes()):
        match = FILE.search(entry["name"])
        if match is None:
            continue
        parent, block = match.groups()
        block = int(block)
        if block in recordings[parent]:
            raise ValueError(f"Duplicate Ch4 block {parent} {block}")
        if entry["bytes"] < HEADER_BYTES or (entry["bytes"] - HEADER_BYTES) % FRAME_BYTES:
            raise ValueError(f"Invalid Ch4 byte count: {entry}")
        recordings[parent][block] = entry
    return recordings


def build_plan():
    by_day = defaultdict(list)
    with (SMOKE / "aspids_log.csv").open(encoding="utf-8-sig", newline="") as log:
        for row in csv.DictReader(log):
            first, last = [datetime.fromisoformat(row[key]) for key in ("start", "end")]
            current = first.date()
            while current <= last.date():
                by_day[current].append((first, last, row))
                current += timedelta(days=1)

    plan = []
    for parent, blocks in sorted(list_ch4().items()):
        stamp = parent.split("_t")[0]
        fmt = "%Y_%m_%d_%H_%M_%S.%f" if "." in stamp else "%Y_%m_%d_%H_%M_%S"
        started = datetime.strptime(stamp, fmt)
        # Retain Round 1's exclusion of blocks subject to the source clock correction.
        if started.date().isoformat() < "2023-05-24":
            continue
        block_start = started
        for number in range(1, max(blocks) + 1):
            if number not in blocks:
                break  # A missing block prevents locating any later file reliably.
            entry = blocks[number]
            frames = (entry["bytes"] - HEADER_BYTES) // FRAME_BYTES
            block_end = block_start + timedelta(seconds=frames / RATE)
            dates = {block_start.date(), block_end.date()}
            annotations = list({(begin, end, row["target"], row["material"], row["noise"])
                                for day in dates for begin, end, row in by_day[day]})
            for begin, end, target, material, noise in sorted(annotations):
                if target not in (*TAXA, NEGATIVE) or material not in MATERIALS or noise != "Silence":
                    continue
                first = max(block_start, begin + timedelta(seconds=1))
                last = min(block_end, end - timedelta(seconds=1))
                offset = max(0, math.ceil((first - block_start).total_seconds() * RATE))
                stop = min(frames, math.floor((last - block_start).total_seconds() * RATE))
                for start_frame in range(offset, stop - FRAMES + 1, FRAMES):
                    start = block_start + timedelta(seconds=start_frame / RATE)
                    end_clip = start + timedelta(seconds=SECONDS)
                    if any(a < end_clip and b > start and (
                        other_noise not in ("Silence", "") or other_target == "Talking" or
                        (other_target in (*TAXA, NEGATIVE, "No Insects (Unconfirmed)", "Unknown Insect", "A lot of Bugs")
                         and (other_target, other_material) != (target, material))
                    ) for a, b, other_target, other_material, other_noise in annotations):
                        continue
                    day = started.date().isoformat()
                    if split_for(day) != split_for(start.date().isoformat()):
                        continue
                    clip_id = hashlib.sha256(f"{entry['name']}:{start_frame}".encode()).hexdigest()[:20]
                    plan.append({
                        "clip_id": clip_id, "date": day, "split": split_for(day), "parent": parent,
                        "source_path": entry["name"], "source_bytes": entry["bytes"], "source_frames": frames,
                        "source_frame": start_frame, "clip_frames": FRAMES, "timestamp": start.isoformat(),
                        "label_start": begin.isoformat(), "label_end": end.isoformat(), "channel": 4,
                        "material": material, "target": target, "label": int(target != NEGATIVE),
                        "label_evidence": "interval_presence_weak" if target != NEGATIVE else "confirmed_no_insects_log",
                    })
            block_start = block_end

    plan.sort(key=lambda row: (row["source_path"], row["source_frame"]))
    unique = []
    for row in plan:
        if (unique and unique[-1]["source_path"] == row["source_path"] and
                unique[-1]["source_frame"] + FRAMES > row["source_frame"]):
            if (unique[-1]["label"], unique[-1]["target"], unique[-1]["material"]) != (
                    row["label"], row["target"], row["material"]):
                raise ValueError(f"Intersecting incompatible clips: {row}")
            continue
        unique.append(row)
    for label in (*ORIGINAL_TAXA, NEGATIVE):
        if not any(row["split"] == "train" and row["material"] == RICE and row["target"] == label for row in unique):
            raise ValueError(f"Missing white-rice training data: {label}")
    if not any(row["split"] == "train" and row["material"] == RICE and row["target"] in MEALWORM for row in unique):
        raise ValueError("Missing white-rice mealworm training data")
    return unique


def fetch(url, byte_range=None):
    headers = {"User-Agent": "ASPID-LoRA-Comparison/1.0"}
    if byte_range:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    return urlopen(Request(url, headers=headers), timeout=65)


def check_header(header, row):
    if len(header) != HEADER_BYTES or header[:4] != b"RIFF" or header[8:16] != b"WAVEfmt " or header[36:40] != b"data":
        raise ValueError(f"Unexpected WAV chunk layout at {row['source_path']}")
    kind, channels, rate, _, alignment, bits = struct.unpack_from("<HHIIHH", header, 20)
    if (kind, channels, rate, alignment, bits) != (1, 1, RATE, FRAME_BYTES, 24):
        raise ValueError(f"Unexpected source PCM format at {row['source_path']}")
    if struct.unpack_from("<I", header, 40)[0] != row["source_frames"] * FRAME_BYTES:
        raise ValueError(f"WAV header does not match the versioned listing at {row['source_path']}")


def read_pcm_range(url, first_byte, last_byte, row, clips_per_transfer):
    data = bytearray()
    transfer_size = FRAMES * FRAME_BYTES * clips_per_transfer
    for begin in range(first_byte, last_byte + 1, transfer_size):
        end = min(last_byte, begin + transfer_size - 1)
        for attempt in range(3):
            try:
                with fetch(url, (begin, end)) as response:
                    expected = f"bytes {begin}-{end}/{row['source_bytes']}"
                    if response.status == 206 and response.headers.get("Content-Range") == expected:
                        part = response.read(end - begin + 1)
                    elif response.status == 200:
                        whole = response.read(last_byte + 1)
                        check_header(whole[:HEADER_BYTES], row)
                        return whole[first_byte:last_byte + 1]
                    else:
                        raise OSError(f"Unexpected response range: {response.headers.get('Content-Range')}")
                    if len(part) != end - begin + 1:
                        raise OSError(f"Short PCM range: {len(part)} bytes")
                data.extend(part)
                break
            except OSError as error:
                if attempt == 2:
                    raise OSError(f"bytes {begin}-{end}: {error}") from error
                time.sleep(0.5 + attempt)
    return data


def download_source(rows):
    first, last = rows[0], rows[-1]
    source = first["source_path"]
    origin = first["source_frame"]
    frame_count = last["source_frame"] + FRAMES - origin
    key = hashlib.sha256(f"{source}:{origin}:{frame_count}".encode()).hexdigest()[:24]
    relative = Path("audio") / f"{key}.pcm"
    path = ROOT / relative
    count = frame_count * FRAME_BYTES
    previous_cache = PREVIOUS / relative
    if not path.exists() and previous_cache.is_file() and previous_cache.stat().st_size == count:
        try:
            path.hardlink_to(previous_cache)
        except OSError:
            shutil.copyfile(previous_cache, path)
    if not path.exists() or path.stat().st_size != count:
        url = DOWNLOAD + quote(source, safe="") + "?raw=true&datasetVersionNumber=2"
        first_byte = HEADER_BYTES + origin * FRAME_BYTES
        last_byte = first_byte + count - 1
        for attempt in range(4):
            try:
                with fetch(url, (0, HEADER_BYTES - 1)) as response:
                    header = response.read(HEADER_BYTES)
                    resolved = response.geturl()
                    if header.startswith(b"PK\x03\x04"):
                        zipped_bytes = header + response.read()
                    else:
                        check_header(header, first)
                        zipped_bytes = None
                if zipped_bytes is not None:
                    with ZipFile(io.BytesIO(zipped_bytes)) as zipped:
                        matches = [name for name in zipped.namelist() if PurePosixPath(name).name == PurePosixPath(source).name]
                        if len(matches) != 1:
                            raise ValueError(f"Missing expected WAV in download: {source}")
                        with wave.open(io.BytesIO(zipped.read(matches[0])), "rb") as wav:
                            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) != (
                                    1, FRAME_BYTES, RATE, first["source_frames"]):
                                raise ValueError(f"Invalid WAV in download: {source}")
                            wav.setpos(origin)
                            data = wav.readframes(frame_count)
                else:
                    data = read_pcm_range(resolved, first_byte, last_byte, first, 4 if attempt < 2 else 1)
                if len(data) != count:
                    raise OSError(f"Short PCM data: {len(data)}/{count}")
                pending = path.with_suffix(".partial")
                pending.write_bytes(data)
                pending.replace(path)
                break
            except (OSError, ValueError) as error:
                if attempt == 3:
                    raise RuntimeError(f"{source}: {error}") from error
                time.sleep(1 + attempt)
    else:
        data = path.read_bytes()
    result = []
    for row in rows:
        offset = (row["source_frame"] - origin) * FRAME_BYTES
        pcm = data[offset:offset + FRAMES * FRAME_BYTES]
        result.append({**row, "pcm_path": relative.as_posix(), "pcm_offset_bytes": offset,
                       "pcm_sha256": hashlib.sha256(pcm).hexdigest()})
    return result


def freeze_manifest(plan, workers):
    groups = defaultdict(list)
    for row in plan:
        groups[row["source_path"]].append(row)
    (ROOT / "audio").mkdir(exist_ok=True)
    print(f"Downloading {len(groups)} Ch4 source files as byte ranges", flush=True)
    manifest = []
    errors = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(download_source, rows): path for path, rows in groups.items()}
        for done, job in enumerate(as_completed(jobs), 1):
            try:
                manifest.extend(job.result())
            except Exception as error:
                errors.append({"path": jobs[job], "error": str(error)})
                print(f"Download error {error}", flush=True)
            if done % 20 == 0 or done == len(jobs):
                print(f"Downloaded {done}/{len(jobs)} source ranges, {len(manifest)} clips, {len(errors)} errors", flush=True)
    write_json(ROOT / "download_errors.json", errors)
    if errors:
        raise RuntimeError("Some downloads failed; run the same command again to retry just the missing ranges")

    # Remove duplicate PCM entirely if it spans groups. Within one group, retain the first source only.
    by_digest = defaultdict(list)
    for row in sorted(manifest, key=lambda item: (item["source_path"], item["source_frame"])):
        by_digest[row["pcm_sha256"]].append(row)
    kept, removed = [], []
    for rows in by_digest.values():
        scope = {(row["date"], row["label"], row["material"], row["target"]) for row in rows}
        if len(scope) == 1:
            kept.append(rows[0])
            removed.extend(rows[1:])
        else:
            removed.extend(rows)
    write_json(ROOT / "deduplication.json", removed)
    write_json(ROOT / "manifest.json", kept)
    with (ROOT / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(kept[0]))
        writer.writeheader()
        writer.writerows(kept)
    return kept


def summarize(rows, path):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["split"], row["material"], row["target"])].append(row)
    totals = []
    for (split, material, target), group in sorted(groups.items()):
        totals.append({"split": split, "material": material, "target": target, "clips": len(group),
                       "minutes": round(len(group) * SECONDS / 60, 3),
                       "parents": len({row["parent"] for row in group}),
                       "dates": dict(sorted(Counter(row["date"] for row in group).items()))})
    write_json(path, totals)
    print(f"{len(rows)} clips, {len(rows) * SECONDS / 60:.2f} min, "
          f"{len({row['date'] for row in rows})} recording days", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    rows = build_plan()
    write_json(ROOT / "download_plan.json", rows)
    summarize(rows, ROOT / "plan_counts.json")
    if not args.plan_only:
        summarize(freeze_manifest(rows, args.workers), ROOT / "manifest_counts.json")


if __name__ == "__main__":
    main()
