"""核对 IRRI 固定提交的 10 s 短 WAV 与 FOSE 候选父 WAV。

用法：
  python IRRI父录音比对.py 仓库目录 --out IRRI父录音映射.csv

环境：Python 3.10+，NumPy。仓库应检出
24ef5c79c0d2de2b8edd314025f56da99d1a9c41。
脚本仅读取录音，并输出校验摘要及匹配位置。
"""

import argparse
import csv
import hashlib
import io
import wave
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

RATE = 8000
CLIP_SAMPLES = 80000
ZIP_SHA256 = "c69fea8f356772baf477a37df3480b27c748c58fe80018cd0f0c80c344e9429d"


def read_pcm(source):
    with wave.open(source, "rb") as wav:
        fmt = (wav.getsampwidth(), wav.getnchannels(), wav.getframerate())
        frames = wav.getnframes()
        data = wav.readframes(frames)
    if fmt != (2, 1, RATE) or len(data) != frames * 2:
        raise ValueError(f"意外的 WAV 格式或长度：{fmt}，{frames} 帧")
    return data


def signature(buffer, start, stop):
    count = stop - start
    first = np.ndarray(count, dtype="<u8", buffer=buffer, offset=start * 2, strides=(2,))
    second = np.ndarray(count, dtype="<u8", buffer=buffer, offset=start * 2 + 8, strides=(2,))
    return first ^ (second * np.uint64(0x9E3779B185EBCA87))


def restore_gain(pcm):
    """枚举满足 y=floor(g*q) 的候选整数幅值 q，并验证整个幅值表。"""
    samples = np.frombuffer(pcm, dtype="<i2")
    levels, index = np.unique(samples, return_inverse=True)
    values = levels.astype(np.float64)
    positive = values[values > 0]
    negative = -values[values < 0]
    if not len(positive) or not len(negative):
        return []
    low = max(positive.min(), negative.min() - 1)
    high = min(positive.min() + 1, negative.min())
    if low >= high or high <= 1:
        return []

    # 幅值台阶较小时，多个候选增益可能对应不同整数解。
    estimates = [(low + high) / 2]
    if low < 24:
        estimates = low + (high - low) * (np.arange(101) + 0.5) / 101
    verified = {}
    for estimate in estimates:
        recovered = np.rint(values / estimate)
        keep = recovered != 0
        y, q = values[keep], recovered[keep]
        lo = max(low, np.max(np.where(q > 0, y / q, (y + 1) / q)))
        hi = min(high, np.min(np.where(q > 0, (y + 1) / q, y / q)))
        if lo < hi and np.array_equal(np.floor(recovered * ((lo + hi) / 2)), values):
            verified[recovered.tobytes()] = (recovered, float(lo), float(hi))
    return [(q[index].astype("<i2").tobytes(), lo, hi) for q, lo, hi in verified.values()]


def select_anchor(pcm):
    blocks = np.frombuffer(pcm, dtype="<i2").astype(np.int32).reshape(-1, 8)
    spread = np.ptp(blocks, axis=1)
    slope = np.abs(np.diff(blocks, axis=1)).sum(axis=1)
    return int(np.argmax(spread * 12 + slope)) * 8


def find_matches(short_files, parent_files, repo):
    signatures = defaultdict(list)
    variants = []
    fingerprints = {}
    for path, payload in short_files:
        pcm = read_pcm(io.BytesIO(payload))
        if len(pcm) != 2 * CLIP_SAMPLES:
            raise ValueError(f"短片段长度不符：{path}")
        restored = restore_gain(pcm)
        fingerprints[path] = (
            hashlib.sha256(pcm).hexdigest(), hashlib.sha256(payload).hexdigest(), len(restored)
        )
        candidates = [("exact_pcm", pcm, 1.0, 1.0)]
        candidates.extend(("inverse_gain_pcm", data, lo, hi) for data, lo, hi in restored)
        for method, data, lo, hi in candidates:
            start = select_anchor(data)
            key = int(signature(data, start, start + 1)[0])
            signatures[key].append((len(variants), start))
            variants.append((path, method, data, lo, hi))

    mask = (1 << 24) - 1
    lookup = np.zeros(mask + 1, dtype=bool)
    for key in signatures:
        lookup[(key ^ (key >> 32)) & mask] = True

    matches = defaultdict(set)
    for i, source in enumerate(parent_files, 1):
        parent_name = source.relative_to(repo).as_posix()
        pcm = read_pcm(str(source))
        count = len(pcm) // 2
        for lo in range(0, count - 7, 1_048_576):
            keys = signature(pcm, lo, min(count - 7, lo + 1_048_576))
            candidates = np.flatnonzero(lookup[(keys ^ (keys >> np.uint64(32))) & np.uint64(mask)])
            for j in candidates:
                for variant, offset in signatures.get(int(keys[j]), ()):
                    path, method, expected, gain_lo, gain_hi = variants[variant]
                    start = 2 * (lo + int(j) - offset)
                    if start >= 0 and pcm[start:start + len(expected)] == expected:
                        matches[path].add((method, parent_name, start // 2, gain_lo, gain_hi))
        if i % 12 == 0 or i == len(parent_files):
            print(f"已扫描 {i}/{len(parent_files)} 个候选 WAV，命中 {sum(bool(v) for v in matches.values())} 个短片段", flush=True)
    return fingerprints, matches


def write_mapping(out, fingerprints, matches):
    with out.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "short_path", "short_pcm_sha256", "short_file_sha256", "inverse_gain_forms",
            "method", "parent_path", "parent_start_sample", "gain_low", "gain_high",
        ])
        for path, hashes in sorted(fingerprints.items()):
            rows = sorted(matches[path]) if path in matches else [("", "", "", "", "")]
            for row in rows:
                writer.writerow([path, *hashes, *row])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="固定提交解出的仓库目录")
    parser.add_argument("--out", type=Path, default=Path("IRRI父录音映射.csv"))
    args = parser.parse_args()

    archive = args.repo / "Insect_WAVs.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ZIP_SHA256:
        raise ValueError("Insect_WAVs.zip 的 SHA-256 与固定提交不符")
    parents = sorted((args.repo / "Insect_wav_files_FOSE").glob("*/*.wav"))
    if len(parents) != 72:
        raise ValueError(f"需要 72 个候选长 WAV，发现 {len(parents)} 个")
    with ZipFile(archive) as z:
        short_names = [name for name in z.namelist() if name.lower().endswith(".wav")]
        if len(short_names) != 1500 or len(set(short_names)) != 1500:
            raise ValueError("需要 1,500 个具唯一归档路径的短 WAV")
        fingerprints, matches = find_matches(((name, z.read(name)) for name in short_names), parents, args.repo)
    write_mapping(args.out, fingerprints, matches)
    counts = Counter((name.split("/")[1], row[0]) for name, group in matches.items() for row in group)
    print("各物种匹配记录", dict(counts))


if __name__ == "__main__":
    main()
