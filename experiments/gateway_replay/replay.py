
"""Replay archived detection messages through a local durable gateway model."""
import argparse
import csv
import hashlib
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "output/beats_lora_round2/four_group_results/D/test_predictions.csv"


def connect(path):
    db = sqlite3.connect(path)
    db.execute(
        "CREATE TABLE IF NOT EXISTS inbox (clip_id TEXT PRIMARY KEY, body TEXT NOT NULL)"
    )
    return db


def accept(db, clip_id, payload, expected_digest):
    actual_digest = hashlib.sha256(payload.encode()).hexdigest()
    if actual_digest != expected_digest:
        return "checksum_failed"
    if json.loads(payload)["clip_id"] != clip_id:
        raise ValueError(f"Payload identifier disagrees with envelope: {clip_id}")
    with db:
        inserted = db.execute(
            "INSERT OR IGNORE INTO inbox VALUES (?, ?)", (clip_id, payload)
        ).rowcount
        if inserted:
            return "persisted"
        body = db.execute("SELECT body FROM inbox WHERE clip_id = ?", (clip_id,)).fetchone()
        if body != (payload,):
            raise ValueError(f"Conflicting duplicate: {clip_id}")
        return "duplicate"


def replay(input_path, database):
    with input_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len({r["clip_id"] for r in rows}) or not rows:
        raise ValueError("Replay needs a nonempty archive with unique clip IDs")

    counters = dict.fromkeys(
        ("messages", "attempts", "pre_delivery_drops", "checksum_rejections",
         "lost_acknowledgments", "duplicate_receipts", "restarts", "persisted"), 0
    )
    retry = []
    with closing(connect(database)) as gateway:
        for n, row in enumerate(rows, 1):
            clip_id = row["clip_id"]
            payload = json.dumps(row, ensure_ascii=False, sort_keys=True)
            digest = hashlib.sha256(payload.encode()).hexdigest()
            counters["messages"] += 1
            counters["attempts"] += 1

            # Deterministic, disjoint fault cases for a reproducible local test.
            fault = n % 40
            if fault == 0:
                counters["pre_delivery_drops"] += 1
                retry.append((clip_id, payload, digest, "persisted"))
                continue
            if fault == 1:
                assert accept(gateway, clip_id, payload + " ", digest) == "checksum_failed"
                counters["checksum_rejections"] += 1
                retry.append((clip_id, payload, digest, "persisted"))
                continue
            assert accept(gateway, clip_id, payload, digest) == "persisted"
            counters["persisted"] += 1
            if fault == 2:
                counters["lost_acknowledgments"] += 1
                retry.append((clip_id, payload, digest, "duplicate"))

    with closing(connect(database)) as gateway:
        counters["restarts"] += 1
        for clip_id, payload, digest, expected in retry:
            counters["attempts"] += 1
            receipt = accept(gateway, clip_id, payload, digest)
            assert receipt == expected
            key = "duplicate_receipts" if receipt == "duplicate" else "persisted"
            counters[key] += 1
        recovered = list(gateway.execute("SELECT clip_id, body FROM inbox ORDER BY clip_id"))
    actual = {clip_id: json.loads(body) for clip_id, body in recovered}
    assert actual == {row["clip_id"]: row for row in rows}
    return {
        "input": input_path.relative_to(ROOT).as_posix(),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "scope": "Local replay of archived prediction metadata with injected faults and SQLite",
        "fault_rule": "row index (1-based) modulo 40: 0 drop, 1 checksum corruption, 2 lost ACK",
        **counters,
        "unique_final_records": len(recovered),
        "lost_records": len(rows) - len(recovered),
        "final_data_equal_to_original": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="grain-gateway-replay-") as tmp:
        result = replay(ARCHIVE, Path(tmp) / "inbox.sqlite3")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
