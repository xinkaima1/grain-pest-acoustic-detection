"""Run a short BEATs_iter3 LoRA training and VRAM measurement on A-SPID clips."""

import argparse
import itertools
import json
import math
import subprocess
import sys
import threading
import time
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchaudio.functional import resample

ROOT = Path(__file__).resolve().parent
LORA_TARGETS = ("q_proj", "v_proj", "out_proj")
sys.path.insert(0, str(ROOT / "vendor"))
from BEATs import BEATs, BEATsConfig


class LoRALinear(nn.Module):
    def __init__(self, original, rank, alpha):
        super().__init__()
        self.original = original
        self.down = nn.Linear(original.in_features, rank, bias=False)
        self.up = nn.Linear(rank, original.out_features, bias=False)
        self.scale = alpha / rank
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.original(x) + self.up(self.down(x)) * self.scale


class GPUMonitor:
    def __init__(self):
        self.samples = []
        self.process = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free",
             "--format=csv,noheader,nounits", "-lms", "100"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        for line in self.process.stdout:
            fields = line.strip().split(",")
            if len(fields) == 2 and all(field.strip().isdigit() for field in fields):
                used, free = map(int, fields)
                self.samples.append({"used_mib": used, "free_mib": free})

    def close(self):
        self.process.terminate()
        self.process.wait(timeout=4)
        self.thread.join(timeout=1)


def load_clips(seconds):
    data = defaultdict(list)
    records = json.loads((ROOT / "clips.json").read_text(encoding="utf-8"))
    for rec in records:
        path = ROOT / rec["clip"]
        with wave.open(str(path), "rb") as file:
            if (file.getnchannels(), file.getsampwidth(), file.getframerate()) != (1, 3, 24_000):
                raise ValueError(f"unexpected source format: {path}")
            pcm = np.frombuffer(file.readframes(24_000 * seconds), np.uint8).reshape(-1, 3)
        pcm = pcm.astype(np.int32)
        integer = pcm[:, 0] | (pcm[:, 1] << 8) | (pcm[:, 2] << 16)
        integer = (integer ^ (1 << 23)) - (1 << 23)
        waveform = resample(torch.from_numpy(integer.astype(np.float32) / (1 << 23)), 24_000, 16_000)
        if waveform.numel() != seconds * 16_000:
            raise ValueError(f"unexpected output length: {path}")
        data[rec["label"]].append((waveform, rec["clip"]))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=10, choices=(5, 10))
    parser.add_argument("--batch-size", type=int, default=2, choices=(2, 4))
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    torch.manual_seed(20261130)
    torch.set_num_threads(2)
    examples = load_clips(args.seconds)
    negative = itertools.cycle(examples[0])
    positive = itertools.cycle(examples[1])
    if any(len(examples[label]) < args.batch_size // 2 for label in (0, 1)):
        raise ValueError("not enough distinct crop files per class")

    monitor = GPUMonitor()
    time.sleep(0.28)
    try:
        torch.cuda.set_device(0)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA BF16 is unavailable")
        device = torch.device("cuda")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        checkpoint = torch.load(ROOT / "BEATs_iter3.pt", map_location="cpu", weights_only=True)
        model = BEATs(BEATsConfig(checkpoint["cfg"]))
        if model.predictor is not None:
            raise ValueError("expected the self-supervised checkpoint without a classifier")
        model.load_state_dict(checkpoint["model"], strict=True)
        del checkpoint
        model.requires_grad_(False)
        for layer in model.encoder.layers[-2:]:
            attention = layer.self_attn
            for target in LORA_TARGETS:
                projection = getattr(attention, target)
                setattr(attention, target, LoRALinear(projection, args.rank, args.rank * 2))
        model = model.to(device).train()
        head = nn.Linear(model.cfg.encoder_embed_dim, 2).to(device).train()
        trainable = {f"beats.{name}": p for name, p in model.named_parameters() if p.requires_grad}
        trainable.update({f"head.{name}": p for name, p in head.named_parameters()})
        if len(trainable) != (2 * len(LORA_TARGETS) * 2) + 2:
            raise RuntimeError(f"unexpected trainable parameters: {list(trainable)}")
        base_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        initial = {k: v.detach().cpu().clone() for k, v in trainable.items()}
        opt = torch.optim.AdamW(list(trainable.values()), lr=2e-4)
        rows = []
        labels = torch.tensor([0, 1] * (args.batch_size // 2), dtype=torch.long, device=device)

        for i in range(args.steps):
            started = time.perf_counter()
            batch = [item for _ in range(args.batch_size // 2) for item in (next(negative), next(positive))]
            audio = torch.stack([item[0] for item in batch]).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                features, _ = model.extract_features(audio)
                logits = head(features.mean(dim=1))
                loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite loss")
            loss.backward()
            opt.step()
            torch.cuda.synchronize()
            row = {"step": i + 1, "loss": float(loss.detach().item()),
                   "tokens": features.shape[1], "seconds": time.perf_counter() - started,
                   "files": [item[1] for item in batch]}
            rows.append(row)
            print(json.dumps(row), flush=True)

        adapter = {name: p.detach().cpu() for name, p in trainable.items()}
        changed = [name for name in adapter if not torch.equal(adapter[name], initial[name])]
        if not any(".up.weight" in name for name in changed):
            raise RuntimeError("LoRA weights did not change")
        if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
            raise RuntimeError("the frozen backbone received parameter gradients")
        torch.cuda.synchronize()
        time.sleep(0.30)
        adapter_path = args.out.with_suffix(".pt")
        torch.save({"state_dict": adapter, "rank": args.rank, "alpha": args.rank * 2,
                    "encoder_last_layers": 2, "targets": LORA_TARGETS}, adapter_path)
        stats = {
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "cuda": torch.version.cuda, "precision": "BF16 autocast with FP32 parameter storage",
            "input_hz": 16_000, "clip_seconds": args.seconds, "batch_size": args.batch_size,
            "steps": args.steps, "rank": args.rank, "alpha": args.rank * 2, "targets": LORA_TARGETS,
            "encoder_last_layers": 2, "python": sys.version.split()[0], "conda_prefix": sys.prefix,
            "trainable_parameters": sum(p.numel() for p in trainable.values()),
            "frozen_parameters": base_params, "updated_parameter_tensors": len(changed),
            "torch_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2),
            "torch_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 2),
            "adapter_file": str(adapter_path), "provenance": "ASPID v2 white rice, Ch4, source log weak labels; smoke train only",
            "step_records": rows,
        }
    finally:
        monitor.close()

    time_samples = monitor.samples
    if time_samples:
        stats.update({
            "smi_baseline_used_mib": time_samples[0]["used_mib"],
            "smi_baseline_free_mib": time_samples[0]["free_mib"],
            "smi_peak_used_mib": max(s["used_mib"] for s in time_samples),
            "smi_min_free_mib": min(s["free_mib"] for s in time_samples),
            "smi_samples": len(time_samples),
        })
    args.out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "step_records"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
