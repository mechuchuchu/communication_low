#!/usr/bin/env python3
"""Step-based CIFAR-10 training with a cyclic power-of-two batch schedule."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from torch import nn
from torch.utils.data import DataLoader, Sampler

from train_quant_cifar import (
    CIFARHFDataset,
    CIFARResNet20LayerNorm,
    CIFAR_MEAN,
    CIFAR_STD,
    Experiment,
    build_optimizers,
    master_dtype as get_master_dtype,
)


def make_cycle(a: int, b: int) -> list[int]:
    if a < 0 or b < 0 or a > b:
        raise ValueError(f"expected 0 <= a <= b, got a={a}, b={b}")
    ascending = list(range(a, b + 1))
    descending = list(range(b - 1, a, -1))
    return [2**power for power in ascending + descending]


class CyclicBatchSampler(Sampler[list[int]]):
    """Yield exactly `steps` batches and reshuffle whenever a dataset pass ends."""

    def __init__(self, dataset_size: int, a: int, b: int, steps: int, seed: int):
        self.dataset_size = dataset_size
        self.batch_sizes = make_cycle(a, b)
        self.steps = steps
        self.seed = seed
        if max(self.batch_sizes) > dataset_size:
            raise ValueError("maximum batch size must not exceed the training set")

    def __len__(self):
        return self.steps

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed)
        order = torch.randperm(self.dataset_size, generator=generator).tolist()
        cursor = 0
        for step in range(self.steps):
            batch_size = self.batch_sizes[step % len(self.batch_sizes)]
            if cursor + batch_size > self.dataset_size:
                order = torch.randperm(self.dataset_size, generator=generator).tolist()
                cursor = 0
            yield order[cursor : cursor + batch_size]
            cursor += batch_size


@torch.no_grad()
def evaluate(model, loader, device, compute_dtype):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    for images, labels in loader:
        images = images.to(device=device, dtype=compute_dtype, non_blocking=True)
        labels = labels.to(device=device, non_blocking=True)
        images = (images.float() / 255.0 - CIFAR_MEAN) / CIFAR_STD
        logits = model(images.to(compute_dtype))
        loss = nn.functional.cross_entropy(logits.float(), labels)
        count = labels.numel()
        total += count
        correct += (logits.argmax(1) == labels).sum().item()
        loss_sum += loss.item() * count
    model.train()
    return loss_sum / total, correct / total


def run_one(args, pair, precision, optimizer_name, lr_policy, train_data, test_loader, device):
    a, b = pair
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False

    compute_dtype = torch.float32 if precision == "fp32" else torch.bfloat16
    master_dtype_name = "fp32" if precision == "fp32" else args.bf16_master_dtype
    master_dt = get_master_dtype(master_dtype_name)
    model = CIFARResNet20LayerNorm().to(device=device, dtype=compute_dtype)
    names, compute_params, masters = [], [], []
    for name, param in model.named_parameters():
        names.append(name)
        compute_params.append(param)
        masters.append(nn.Parameter(param.detach().to(master_dt).clone()))

    run_name = f"{precision}_{optimizer_name}_a{a}_b{b}_{lr_policy}"
    experiment = Experiment(run_name, optimizer_name, master_dtype_name)
    optimizers = build_optimizers(experiment, masters, names, args.adamw_lr)

    def sync_compute_weights():
        with torch.no_grad():
            for compute_param, master in zip(compute_params, masters):
                compute_param.copy_(master.to(compute_dtype))

    sync_compute_weights()
    batch_sampler = CyclicBatchSampler(len(train_data), a, b, args.steps, seed)
    worker_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_data,
        batch_sampler=batch_sampler,
        num_workers=args.workers,
        pin_memory=True,
        generator=worker_generator,
    )

    rows = []
    started = time.perf_counter()
    last_test_loss = None
    last_test_accuracy = None
    batch_cycle = batch_sampler.batch_sizes
    base_lrs = [[group["lr"] for group in optimizer.param_groups] for optimizer, _ in optimizers]
    model.train()
    examples_seen = 0
    for step, (images, labels) in enumerate(train_loader, start=1):
        for optimizer, _ in optimizers:
            optimizer.zero_grad(set_to_none=True)
        images = images.to(device=device, dtype=compute_dtype, non_blocking=True)
        examples_seen += images.shape[0]
        batch_size = images.shape[0]
        lr_multiplier = 1.0
        if lr_policy == "sqrt_batch" and batch_size < 128:
            lr_multiplier = float(np.sqrt(batch_size / 128.0))
        for (optimizer, _), group_lrs in zip(optimizers, base_lrs):
            for group, base_lr in zip(optimizer.param_groups, group_lrs):
                group["lr"] = base_lr * lr_multiplier
        labels = labels.to(device=device, non_blocking=True)
        images = (images.float() / 255.0 - CIFAR_MEAN) / CIFAR_STD
        logits = model(images.to(compute_dtype))
        loss = nn.functional.cross_entropy(logits.float(), labels)
        grads = torch.autograd.grad(loss, compute_params)
        for master, grad in zip(masters, grads):
            master.grad = grad.detach().to(master.dtype)
        for optimizer, _ in optimizers:
            optimizer.step()
        sync_compute_weights()

        current_test_loss = None
        current_test_accuracy = None
        if step % args.eval_interval == 0 or step == args.steps:
            last_test_loss, last_test_accuracy = evaluate(model, test_loader, device, compute_dtype)
            current_test_loss = last_test_loss
            current_test_accuracy = last_test_accuracy

        rows.append({
            "run": run_name,
            "a": a,
            "b": b,
            "precision": precision,
            "master_dtype": master_dtype_name,
            "optimizer": optimizer_name,
            "lr_policy": lr_policy,
            "lr_multiplier": lr_multiplier,
            "adamw_lr": args.adamw_lr * lr_multiplier,
            "muon_lr": (0.02 * lr_multiplier) if optimizer_name == "muon" else None,
            "step": step,
            "batch_size": images.shape[0],
            "examples_seen": examples_seen,
            "cycle_batch_sizes": ",".join(map(str, batch_cycle)),
            "train_loss": float(loss.item()),
            "train_accuracy": float((logits.argmax(1) == labels).float().mean().item()),
            "test_loss": current_test_loss,
            "test_accuracy": current_test_accuracy,
        })
        if step % args.log_interval == 0 or step == 1 or step == args.steps:
            test_text = "pending" if current_test_accuracy is None else f"{current_test_accuracy:.4%}"
            print(
                f"{run_name} step {step}/{args.steps} batch={images.shape[0]} "
                f"loss={loss.item():.4f} train_acc={rows[-1]['train_accuracy']:.4%} "
                f"test_acc={test_text}",
                flush=True,
            )

    elapsed = time.perf_counter() - started
    return {
        "run": run_name,
        "a": a,
        "b": b,
        "cycle_batch_sizes": batch_cycle,
        "cycle_steps": len(batch_cycle),
        "precision": precision,
        "master_dtype": master_dtype_name,
        "optimizer": optimizer_name,
        "lr_policy": lr_policy,
        "max_adamw_lr": args.adamw_lr,
        "max_muon_lr": 0.02 if optimizer_name == "muon" else None,
        "steps": args.steps,
        "examples_seen": examples_seen,
        "eval_interval": args.eval_interval,
        "final_test_loss": last_test_loss,
        "final_test_accuracy": last_test_accuracy,
        "elapsed_seconds": elapsed,
        "seed": seed,
        "torch_version": torch.__version__,
        "torchao_version": __import__("torchao").__version__,
        "device": torch.cuda.get_device_name(device),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "rows": rows,
    }


def rolling(values, window):
    values = np.asarray(values, dtype=float)
    cumulative = np.cumsum(np.insert(values, 0, 0.0))
    ends = np.arange(1, len(values) + 1)
    starts = np.maximum(0, ends - window)
    return (cumulative[ends] - cumulative[starts]) / (ends - starts)


def main():
    parser = argparse.ArgumentParser(description="CIFAR-10 power-of-two cyclic batch-size sweep")
    parser.add_argument("--output-dir", default="results/batch_cycle")
    parser.add_argument("--pairs", nargs="+", default=["6:6", "5:7", "5:8", "6:8", "2:9", "3:9", "7:9"], help="a:b exponent pairs")
    parser.add_argument("--precisions", nargs="+", choices=["fp32", "bf16"], default=["bf16"])
    parser.add_argument("--optimizers", nargs="+", choices=["adamw", "muon"], default=["adamw", "muon"])
    parser.add_argument("--lr-policies", nargs="+", choices=["fixed", "sqrt_batch"], default=["fixed", "sqrt_batch"])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--adamw-lr", type=float, default=1e-3)
    parser.add_argument("--bf16-master-dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-limit", type=int, default=50000)
    parser.add_argument("--test-limit", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--plot-smoothing", type=int, default=25)
    args = parser.parse_args()

    pairs = []
    for spec in args.pairs:
        match = re.fullmatch(r"(\d+):(\d+)", spec)
        if not match:
            raise SystemExit(f"invalid pair {spec!r}; use a:b, e.g. 5:8")
        pairs.append((int(match.group(1)), int(match.group(2))))
    for a, b in pairs:
        make_cycle(a, b)
    if args.steps < 1 or args.eval_interval < 1 or args.log_interval < 1:
        raise SystemExit("steps, eval-interval, and log-interval must be positive")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    print(f"HF_ENDPOINT={os.environ['HF_ENDPOINT']}", flush=True)
    print("Loading CIFAR-10 from Hugging Face mirror...", flush=True)
    hf_data = load_dataset("uoft-cs/cifar10")
    train_data = CIFARHFDataset(hf_data["train"], args.train_limit, augment=True)
    test_data = CIFARHFDataset(hf_data["test"], args.test_limit, augment=False)
    test_loader = DataLoader(test_data, batch_size=256, shuffle=False, num_workers=args.workers, pin_memory=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_summaries = []
    all_rows = []
    device = torch.device("cuda")
    for a_b in pairs:
        for precision in args.precisions:
            for optimizer_name in args.optimizers:
                for lr_policy in args.lr_policies:
                    print(f"Starting {precision}/{optimizer_name}/{lr_policy} cycle {a_b[0]}:{a_b[1]} -> {make_cycle(*a_b)}", flush=True)
                    result = run_one(args, a_b, precision, optimizer_name, lr_policy, train_data, test_loader, device)
                    rows = result.pop("rows")
                    all_rows.extend(rows)
                    run_summaries.append(result)
                    safe_name = result["run"]
                    with (output_dir / f"steps_{safe_name}.csv").open("w", newline="", encoding="utf-8") as f:
                        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                        writer.writeheader()
                        writer.writerows(rows)
                    with (output_dir / "runs.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps(result, ensure_ascii=False) + "\n")
                    print(json.dumps(result, ensure_ascii=False), flush=True)

    if all_rows:
        fields = list(all_rows[0].keys())
        with (output_dir / "all_steps.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(all_rows)
        with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[k for k in run_summaries[0].keys() if k != "rows"])
            writer.writeheader()
            writer.writerows(run_summaries)

        for a, b in pairs:
            pair_runs = [r for r in run_summaries if r["a"] == a and r["b"] == b]
            fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
            for summary in pair_runs:
                df_rows = [row for row in all_rows if row["run"] == summary["run"]]
                steps = np.array([r["step"] for r in df_rows])
                label = f"{summary['precision']}-{summary['optimizer']}-{summary['lr_policy']}"
                losses = np.array([r["train_loss"] for r in df_rows], dtype=float)
                train_acc = np.array([r["train_accuracy"] for r in df_rows], dtype=float)
                axes[0].plot(steps, rolling(losses, args.plot_smoothing), label=label)
                axes[1].plot(steps, rolling(train_acc, args.plot_smoothing), label=label)
                test_points = [(r["step"], r["test_accuracy"]) for r in df_rows if r["test_accuracy"] is not None]
                axes[2].plot([x[0] for x in test_points], [x[1] for x in test_points], marker="o", label=label)
            axes[0].set_ylabel(f"Train loss (rolling {args.plot_smoothing})")
            axes[1].set_ylabel(f"Train accuracy (rolling {args.plot_smoothing})")
            axes[2].set_ylabel("Test accuracy")
            axes[2].set_xlabel("Optimizer step")
            for ax in axes:
                ax.grid(True, alpha=0.3)
                ax.legend()
            fig.suptitle(f"CIFAR-10 ResNet-20-LN cyclic batch size: 2^{a} ↔ 2^{b} ({make_cycle(a, b)})")
            fig.tight_layout()
            fig.savefig(output_dir / f"cycle_a{a}_b{b}.png", dpi=150)
            plt.close(fig)

        (output_dir / "README.md").write_text(
            "# Cyclic batch-size experiment\n\n"
            "CIFAR-10 ResNet-20 with LayerNorm; train augmentation uses random crop and horizontal flip. "
            "Batch size cycles upward through powers of two from 2^a to 2^b, then back down, once per optimizer step. "
            "Each step applies one optimizer update with no gradient accumulation. FP32 and BF16 compute are compared; "
            "BF16 defaults to FP32 master weights. Fixed LR uses AdamW 1e-3 and Muon 0.02. The sqrt_batch policy "
            "uses max_lr * sqrt(batch/128) below batch 128 and max_lr at 128 or above. `all_steps.csv` and per-run step CSVs contain raw step metrics. "
            "Test metrics are recorded at the configured evaluation interval; charts show smoothed training curves and test accuracy.\n",
            encoding="utf-8",
        )
        print(f"Wrote step logs and plots to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
