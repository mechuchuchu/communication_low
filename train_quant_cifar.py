#!/usr/bin/env python3
"""CIFAR-10 BF16 training with quantize/dequantize experiments.

The model always computes with BF16 parameters. Optional quantization is a
round-trip (FP8/NVFP4 -> BF16) applied to each microbatch gradient before it
enters a BF16 accumulation buffer, or to master weights before the next
forward pass. NVFP4 is exercised as a tensor-format conversion; its native
training kernels require newer hardware than this script assumes.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

# Hugging Face libraries read this setting during import.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import torch
from datasets import load_dataset
from PIL import ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchao.float8.float8_training_tensor import to_fp8_saturated
from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor


class CIFARHFDataset(Dataset):
    def __init__(self, hf_split, limit: int | None = None, augment: bool = False):
        self.rows = hf_split.select(range(min(limit, len(hf_split)))) if limit else hf_split
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = row["img"].convert("RGB")
        if self.augment:
            image = ImageOps.expand(image, border=4, fill=0)
            left, top = random.randint(0, 8), random.randint(0, 8)
            image = image.crop((left, top, left + 32, top + 32))
            if random.random() < 0.5:
                image = ImageOps.mirror(image)
        array = np.asarray(image, dtype=np.uint8).copy()
        return torch.from_numpy(array).permute(2, 0, 1), int(row["label"])


class FlatConv2d(nn.Module):
    """A Conv2d whose master parameter is a 2D matrix for Muon and QDQ."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels * kernel_size * kernel_size))
        nn.init.kaiming_normal_(
            self.weight.view(out_channels, in_channels, kernel_size, kernel_size),
            mode="fan_out",
            nonlinearity="relu",
        )

    def forward(self, x):
        weight = self.weight.view(self.out_channels, self.in_channels, self.kernel_size, self.kernel_size)
        return nn.functional.conv2d(x, weight, None, self.stride, self.padding)


class ChannelLayerNorm(nn.Module):
    """LayerNorm over channels at each spatial location (NCHW input)."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        x = self.norm(x.permute(0, 2, 3, 1))
        return x.permute(0, 3, 1, 2).contiguous()


class BasicBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = FlatConv2d(in_channels, out_channels, 3, stride=stride, padding=1)
        self.norm1 = ChannelLayerNorm(out_channels)
        self.conv2 = FlatConv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = ChannelLayerNorm(out_channels)
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x):
        shortcut = x
        if self.stride != 1:
            shortcut = shortcut[:, :, :: self.stride, :: self.stride]
        if self.out_channels != self.in_channels:
            missing = self.out_channels - self.in_channels
            shortcut = nn.functional.pad(shortcut, (0, 0, 0, 0, missing // 2, missing - missing // 2))
        y = nn.functional.relu(self.norm1(self.conv1(x)))
        y = self.norm2(self.conv2(y))
        return nn.functional.relu(y + shortcut)


class CIFARResNet20LayerNorm(nn.Module):
    """CIFAR ResNet-20: 3x3 stem, 3 stages x 3 basic blocks, channel LayerNorm."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(FlatConv2d(3, 16, 3, padding=1), ChannelLayerNorm(16), nn.ReLU())
        self.stage1 = self._stage(16, 16, stride=1)
        self.stage2 = self._stage(16, 32, stride=2)
        self.stage3 = self._stage(32, 64, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(64, 10)

    @staticmethod
    def _stage(in_channels: int, out_channels: int, stride: int):
        return nn.Sequential(
            BasicBlock(in_channels, out_channels, stride),
            BasicBlock(out_channels, out_channels),
            BasicBlock(out_channels, out_channels),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.classifier(self.pool(x).flatten(1))


@dataclass(frozen=True)
class Experiment:
    name: str
    optimizer: str
    master_dtype: str
    grad_quant: str = "none"
    weight_quant: str = "none"


EXPERIMENTS = [
    Experiment("adam_fp32_baseline", "adamw", "fp32"),
    Experiment("adam_fp32_grad_e5m2", "adamw", "fp32", grad_quant="fp8_e5m2"),
    Experiment("adam_fp32_grad_nvfp4", "adamw", "fp32", grad_quant="nvfp4"),
    Experiment("adam_bf16_grad_e5m2", "adamw", "bf16", grad_quant="fp8_e5m2"),
    Experiment("muon_fp32_grad_e5m2", "muon", "fp32", grad_quant="fp8_e5m2"),
    Experiment("muon_fp32_grad_nvfp4", "muon", "fp32", grad_quant="nvfp4"),
    Experiment("adam_fp32_weight_e4m3", "adamw", "fp32", weight_quant="fp8_e4m3"),
    Experiment("adam_fp32_weight_nvfp4", "adamw", "fp32", weight_quant="nvfp4"),
    Experiment("adam_fp32_both_e4m3_e5m2", "adamw", "fp32", grad_quant="fp8_e5m2", weight_quant="fp8_e4m3"),
    Experiment("adam_fp32_both_nvfp4", "adamw", "fp32", grad_quant="nvfp4", weight_quant="nvfp4"),
    Experiment("adam_bf16_both_e4m3_e5m2", "adamw", "bf16", grad_quant="fp8_e5m2", weight_quant="fp8_e4m3"),
    Experiment("adam_bf16_both_nvfp4", "adamw", "bf16", grad_quant="nvfp4", weight_quant="nvfp4"),
    Experiment("muon_fp32_both_e4m3_e5m2", "muon", "fp32", grad_quant="fp8_e5m2", weight_quant="fp8_e4m3"),
    Experiment("muon_fp32_both_nvfp4", "muon", "fp32", grad_quant="nvfp4", weight_quant="nvfp4"),
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def master_dtype(name: str) -> torch.dtype:
    return torch.float32 if name == "fp32" else torch.bfloat16


@torch.no_grad()
def quantize_dequantize(x: torch.Tensor, fmt: str, out_dtype=torch.bfloat16) -> torch.Tensor:
    """Round-trip a high-precision tensor through a TorchAO-supported format."""
    if fmt == "none":
        return x.to(out_dtype)
    source = x.detach().contiguous()
    if source.dtype not in (torch.bfloat16, torch.float32):
        source = source.to(torch.bfloat16)
    if fmt in ("fp8_e4m3", "fp8_e5m2"):
        # Dynamic per-tensor scaling. Weights use E4M3FN; gradients use E5M2.
        float8_dtype = torch.float8_e4m3fn if fmt == "fp8_e4m3" else torch.float8_e5m2
        limit = torch.finfo(float8_dtype).max
        amax = source.float().abs().amax()
        scale = torch.clamp(amax / limit, min=torch.finfo(torch.float32).tiny)
        packed = to_fp8_saturated(source.float() / scale, float8_dtype)
        return (packed.to(torch.float32) * scale).to(out_dtype)
    if fmt == "nvfp4":
        original_shape = source.shape
        if source.ndim == 1:
            source = source.reshape(1, -1)
        elif source.ndim > 2:
            source = source.reshape(source.shape[0], -1)
        original_cols = source.shape[-1]
        padded_cols = (original_cols + 15) // 16 * 16
        if padded_cols != original_cols:
            source = torch.nn.functional.pad(source, (0, padded_cols - original_cols))
        packed = NVFP4Tensor.to_nvfp4(source.contiguous(), block_size=16)
        restored = packed.dequantize(torch.bfloat16)[..., :original_cols]
        return restored.reshape(original_shape).to(out_dtype)
    raise ValueError(f"unknown quantization format {fmt!r}")


def build_optimizers(
    experiment: Experiment,
    masters: list[nn.Parameter],
    names: list[str],
    lr: float,
    muon_lr: float = 0.02,
):
    if experiment.optimizer == "adamw":
        return [(torch.optim.AdamW(masters, lr=lr, weight_decay=1e-4), masters)]

    # PyTorch Muon supports 2D hidden weights. Biases remain on AdamW.
    muon_params, adam_params = [], []
    for name, param in zip(names, masters):
        (muon_params if param.ndim == 2 else adam_params).append(param)
    optimizers = []
    if muon_params:
        optimizers.append((torch.optim.Muon(muon_params, lr=muon_lr, weight_decay=1e-4), muon_params))
    if adam_params:
        optimizers.append((torch.optim.AdamW(adam_params, lr=lr, weight_decay=1e-4), adam_params))
    return optimizers


def batches_for_step(loader: Iterable, count: int):
    iterator = iter(loader)
    while True:
        chunk = []
        try:
            for _ in range(count):
                chunk.append(next(iterator))
        except StopIteration:
            pass
        if not chunk:
            return
        yield chunk


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    for images, labels in loader:
        images = images.to(device=device, dtype=torch.bfloat16, non_blocking=True)
        labels = labels.to(device=device, non_blocking=True)
        images = (images.float() / 255.0 - CIFAR_MEAN) / CIFAR_STD
        images = images.to(torch.bfloat16)
        logits = model(images)
        loss = nn.functional.cross_entropy(logits.float(), labels)
        total += labels.numel()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        loss_sum += loss.item() * labels.numel()
    model.train()
    return loss_sum / total, correct / total


CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465], device="cuda").view(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616], device="cuda").view(1, 3, 1, 1)


def run_experiment(experiment: Experiment, args, train_loader, test_loader, device):
    seed_everything(args.seed)
    model = CIFARResNet20LayerNorm().to(device=device, dtype=torch.bfloat16)
    names, compute_params, masters = [], [], []
    for name, param in model.named_parameters():
        names.append(name)
        compute_params.append(param)
        masters.append(nn.Parameter(param.detach().to(master_dtype(experiment.master_dtype)).clone()))

    optimizers = build_optimizers(experiment, masters, names, args.lr, args.muon_lr)
    accum = [torch.zeros_like(param, dtype=torch.bfloat16, device=device) for param in compute_params]

    def sync_compute_weights():
        with torch.no_grad():
            for compute_param, master in zip(compute_params, masters):
                view = quantize_dequantize(master, experiment.weight_quant)
                compute_param.copy_(view.to(torch.bfloat16))

    sync_compute_weights()
    training_seconds = 0.0
    step_losses = []
    epoch_history = []
    model.train()
    optimizer_steps = 0
    for epoch in range(args.epochs):
        epoch_loss_offset = len(step_losses)
        epoch_started = time.perf_counter()
        for batch_group in batches_for_step(train_loader, args.accum_steps):
            for optimizer, _ in optimizers:
                optimizer.zero_grad(set_to_none=True)
            for acc in accum:
                acc.zero_()
            num_microbatches = len(batch_group)
            for images, labels in batch_group:
                images = images.to(device=device, dtype=torch.bfloat16, non_blocking=True)
                labels = labels.to(device=device, non_blocking=True)
                images = (images.float() / 255.0 - CIFAR_MEAN) / CIFAR_STD
                images = images.to(torch.bfloat16)
                logits = model(images)
                loss = nn.functional.cross_entropy(logits.float(), labels) / num_microbatches
                grads = torch.autograd.grad(loss, compute_params)
                for buffer, grad in zip(accum, grads):
                    # Every microbatch gradient is quantized, restored to BF16,
                    # then accumulated. The accumulation buffer is always BF16.
                    restored = quantize_dequantize(grad, experiment.grad_quant)
                    buffer.add_(restored.to(torch.bfloat16))
                step_losses.append(float(loss.item() * num_microbatches))

            for master, buffer in zip(masters, accum):
                master.grad = buffer.to(dtype=master.dtype)
            for optimizer, _ in optimizers:
                optimizer.step()
            optimizer_steps += 1
            sync_compute_weights()
        training_seconds += time.perf_counter() - epoch_started
        epoch_test_loss, epoch_test_accuracy = evaluate(model, test_loader, device)
        epoch_train_loss = float(np.mean(step_losses[epoch_loss_offset:]))
        epoch_history.append({
            "epoch": epoch + 1,
            "train_loss": epoch_train_loss,
            "test_loss": epoch_test_loss,
            "test_accuracy": epoch_test_accuracy,
        })
        print(
            f"{experiment.name} epoch {epoch + 1}/{args.epochs}: "
            f"train_loss={epoch_train_loss:.4f} test_loss={epoch_test_loss:.4f} "
            f"test_accuracy={epoch_test_accuracy:.4%}",
            flush=True,
        )

    train_seconds = training_seconds
    test_loss = epoch_history[-1]["test_loss"]
    test_accuracy = epoch_history[-1]["test_accuracy"]
    peak_epoch = max(epoch_history, key=lambda item: item["test_accuracy"])
    record = {
        **asdict(experiment),
        "model": "CIFARResNet20LayerNorm",
        "seed": args.seed,
        "epochs": args.epochs,
        "train_examples": len(train_loader.dataset),
        "test_examples": len(test_loader.dataset),
        "microbatch_size": args.batch_size,
        "accum_steps": args.accum_steps,
        "effective_batch_size": args.batch_size * args.accum_steps,
        "adamw_lr": args.lr,
        "muon_lr": args.muon_lr if experiment.optimizer == "muon" else None,
        "weight_decay": 1e-4,
        "optimizer_steps": optimizer_steps,
        "train_loss_mean": float(np.mean(step_losses)) if step_losses else None,
        "epoch_history": epoch_history,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "peak_test_accuracy": peak_epoch["test_accuracy"],
        "peak_test_epoch": peak_epoch["epoch"],
        "train_seconds": train_seconds,
        "torch_version": torch.__version__,
        "torchao_version": __import__("torchao").__version__,
        "device": torch.cuda.get_device_name(device),
        "device_capability": ".".join(map(str, torch.cuda.get_device_capability(device))),
        "native_nvfp4_training_kernel": False,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results/cifar_quant")
    parser.add_argument("--train-limit", type=int, default=50000)
    parser.add_argument("--test-limit", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64, help="microbatch size")
    parser.add_argument("--accum-steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--muon-lr", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--experiments", nargs="+", default=[e.name for e in EXPERIMENTS])
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this experiment")
    print(f"HF_ENDPOINT={os.environ['HF_ENDPOINT']}", flush=True)
    print("Loading uoft-cs/cifar10 from Hugging Face mirror...", flush=True)
    hf_data = load_dataset("uoft-cs/cifar10")
    train_data = CIFARHFDataset(hf_data["train"], args.train_limit, augment=True)
    test_data = CIFARHFDataset(hf_data["test"], args.test_limit)
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    test_loader = DataLoader(test_data, batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

    selected = [exp for exp in EXPERIMENTS if exp.name in args.experiments]
    unknown = set(args.experiments) - {e.name for e in EXPERIMENTS}
    if unknown:
        raise SystemExit(f"unknown experiments: {sorted(unknown)}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "results.jsonl"
    records = []
    for experiment in selected:
        train_loader.generator.manual_seed(args.seed)
        print(f"Starting {experiment.name}", flush=True)
        record = run_experiment(experiment, args, train_loader, test_loader, torch.device("cuda"))
        records.append(record)
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps(record, ensure_ascii=False), flush=True)

    if records:
        csv_path = output_dir / "results.csv"
        write_header = not csv_path.exists()
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            if write_header:
                writer.writeheader()
            writer.writerows(records)

        md_path = output_dir / "summary.md"
        all_records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        cols = ["name", "optimizer", "master_dtype", "grad_quant", "weight_quant", "test_accuracy", "peak_test_accuracy", "peak_test_epoch", "test_loss", "train_seconds"]
        lines = ["# CIFAR-10 BF16 quantization experiment", "", f"Dataset: `uoft-cs/cifar10` via `{os.environ['HF_ENDPOINT']}`", "", "| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
        for row in all_records:
            vals = [f"{row.get(c, ''):.4f}" if c in {"test_accuracy", "peak_test_accuracy", "test_loss", "train_seconds"} else str(row.get(c, "")) for c in cols]
            lines.append("| " + " | ".join(vals) + " |")
        first = all_records[0]
        lines += [
            "",
            f"Protocol: {first['epochs']} epoch(s), {first['train_examples']} train images, {first['test_examples']} test images; seed {first['seed']} is reset for each run so initialization and shuffle order match. Microbatch {first['microbatch_size']} × accumulation {first['accum_steps']} = effective batch {first['effective_batch_size']}.",
            f"Model: CIFAR ResNet-20 with channel LayerNorm and random crop/flip training augmentation. Model compute uses BF16. AdamW LR is {first['adamw_lr']}; Muon LR is {first['muon_lr'] or args.muon_lr} for 2D convolution/classifier weights, with AdamW LR {first['adamw_lr']} for 1D LayerNorm parameters. Weight decay is 1e-4. Master weights are BF16 or FP32 as shown.",
            "",
            "Gradient quantization happens on every microbatch; each result is converted to BF16 before addition to the BF16 accumulation buffer. Optimizer update follows accumulation. FP8 weights use per-tensor E4M3FN; FP8 gradients use per-tensor E5M2. Quantized weights are dequantized to BF16 before model compute.",
            "Peak test accuracy is reported for reference from the per-epoch trace; no best-epoch checkpoint is selected.",
            "",
            f"Runtime: {first['torch_version']}, TorchAO {first['torchao_version']}, {first['device']} (SM {first['device_capability']}), native NVFP4 training kernel: unavailable.",
            "",
            "NVFP4 is measured as TorchAO tensor-format quantize/dequantize only. Results use one seed and are exploratory, not a multi-seed accuracy comparison.",
            "",
        ]
        md_path.write_text("\n".join(lines), encoding="utf-8")
        print(f"Wrote {jsonl_path}, {csv_path}, and {md_path}", flush=True)


if __name__ == "__main__":
    main()
