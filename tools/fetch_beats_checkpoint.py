"""Download the pinned BEATs checkpoint and verify it before use."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    directory = Path(__file__).resolve().parents[1] / "output" / "beats_lora_smoke"
    metadata = json.loads((directory / "checkpoint_source.json").read_bytes())
    checkpoint = directory / "BEATs_iter3.pt"
    expected = metadata["sha256"]
    if checkpoint.is_file():
        if checkpoint.stat().st_size == metadata["bytes"] and digest(checkpoint) == expected:
            print(f"Verified checkpoint: {checkpoint}")
            return
        raise ValueError(f"Existing checkpoint does not match the pinned digest: {checkpoint}")
    pending = checkpoint.with_suffix(".partial")
    with urlopen(metadata["url"], timeout=90) as response, pending.open("wb") as stream:
        while chunk := response.read(4 * 1024 * 1024):
            stream.write(chunk)
    if pending.stat().st_size != metadata["bytes"] or digest(pending) != expected:
        raise ValueError("Downloaded checkpoint failed size or SHA-256 verification")
    pending.replace(checkpoint)
    print(f"Verified checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
