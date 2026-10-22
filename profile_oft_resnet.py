#!/usr/bin/env python3
"""
Профилирование одного шага ResNet-18 с OFT / OFTv2 / full / colora.

Две фазы (CUDA, если доступен):
  1) forward-only — conv vs построение R vs merge / apply по картам;
  2) forward + backward + optimizer.step.

По умолчанию OFT делает W' = R W0 и один conv2d (не R по активациям).

Пример:
  python profile_oft_resnet.py --compare --dataset octmnist --batch-size 32 --oft-block-size 64
  python profile_oft_resnet.py --adaptation oft --dataset cifar10 --batch-size 128 --oft-block-size 64
  python profile_oft_resnet.py --adaptation oft --oft-apply-on-activations   # старый медленный путь
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter

import torch
import torch.nn.functional as F

from oft_conv_adapters import OFTConv2d
from train_resnet18_cifar10 import (
    Adaptation,
    apply_adaptation,
    build_model,
    count_trainable_params,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Profile one ResNet-18 step (OFT / baselines)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument(
        "--adaptation",
        type=str,
        default="oft",
        choices=("full", "oft", "oftv2", "randomft", "blockft", "colora"),
    )
    p.add_argument(
        "--oft-block-size",
        "--block-size",
        type=int,
        default=8,
        dest="oft_block_size",
        metavar="B",
        help=(
            "OFT / OFTv2 only: requested orthogonal block size along C_out. If a layer does not divide "
            "by B, it falls back to the largest valid divisor <= B. Alias: --block-size."
        ),
    )
    p.add_argument("--oft-neumann-terms", type=int, default=5)
    p.add_argument(
        "--random-block-size",
        type=int,
        default=8,
        help="RandomFT requested block size (per-layer fallback like oft-block-size)",
    )
    p.add_argument(
        "--blockft-block-size",
        type=int,
        default=8,
        help="BlockFT requested block size (per-layer fallback like oft-block-size)",
    )
    p.add_argument(
        "--block-size-sweep",
        type=str,
        default="",
        help="Comma-separated block sizes to profile in one run, e.g. 64,128,256",
    )
    p.add_argument("--colora-rank", type=int, default=0)
    p.add_argument("--adapt-last-conv-layers", type=int, default=0)
    p.add_argument("--peft-prefix-full", action="store_true")
    p.add_argument("--amp", action="store_true", help="AMP forward+backward (CUDA only)")
    p.add_argument("--warmup", type=int, default=5, help="Warmup iterations before profiling")
    p.add_argument("--active", type=int, default=3, help="Profiled iterations inside one context")
    p.add_argument(
        "--chrome-prefix",
        type=str,
        default="",
        help="If set, export Chrome JSON traces as {prefix}_forward.json and {prefix}_train.json",
    )
    p.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available")
    p.add_argument(
        "--dataset",
        type=str,
        default="cifar10",
        choices=("cifar10", "octmnist"),
        help="cifar10: 32×32 stem; octmnist: ImageNet stem, 224×224 dummy input",
    )
    p.add_argument(
        "--oft-apply-on-activations",
        action="store_true",
        help="OFT: old path conv(W0) then R on feature maps (slow on large H×W)",
    )
    p.add_argument(
        "--compare",
        action="store_true",
        help="Wall-clock + profiler: full FT vs OFT-merge vs OFT-apply-on-activations",
    )
    p.add_argument(
        "--bench-iters",
        type=int,
        default=30,
        help="Timed train steps for --compare (after warmup)",
    )
    return p.parse_args(argv)


def _activities(device: torch.device) -> list:
    acts: list = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        acts.append(torch.profiler.ProfilerActivity.CUDA)
    return acts


def _sort_key(device: torch.device) -> str:
    return "self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total"


def _print_table(title: str, prof: torch.profiler.profile, device: torch.device) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    sk = _sort_key(device)
    try:
        print(prof.key_averages().table(sort_by=sk, row_limit=40))
    except Exception as e:  # pragma: no cover
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=40))
        print(f"(note: sort_by {sk} failed: {e})", flush=True)


def _export_chrome(prof: torch.profiler.profile, path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    prof.export_chrome_trace(path)
    print(f"chrome trace: {path}", flush=True)


def _collect_hotspots(prof: torch.profiler.profile, device: torch.device) -> dict[str, float]:
    want = (
        "OFTConv2d.get_R_stacked",
        "OFTConv2d.apply_block_diag_channel",
        "OFTConv2d.merge_RW",
        "OFTConv2d.conv2d",
        "aten::convolution_backward",
    )
    out = {k: 0.0 for k in want}
    for evt in prof.key_averages():
        key = evt.key
        if key in out:
            if device.type == "cuda":
                # PyTorch versions differ: prefer CUDA-specific field if present, else device-generic.
                t_us = getattr(evt, "self_cuda_time_total", None)
                if t_us is None:
                    t_us = getattr(evt, "self_device_time_total", 0.0)
            else:
                t_us = evt.self_cpu_time_total
            out[key] = float(t_us) / 1000.0
    return out


def _print_hotspot_summary(
    block_size: int,
    fwd_hot: dict[str, float],
    train_hot: dict[str, float],
    device: torch.device,
) -> None:
    unit = "cuda_ms" if device.type == "cuda" else "cpu_ms"
    print(
        f"[hotspots][block_size={block_size}] "
        f"forward: get_R={fwd_hot['OFTConv2d.get_R_stacked']:.3f} {unit}, "
        f"merge_RW={fwd_hot['OFTConv2d.merge_RW']:.3f} {unit}, "
        f"apply_R={fwd_hot['OFTConv2d.apply_block_diag_channel']:.3f} {unit}, "
        f"conv2d={fwd_hot['OFTConv2d.conv2d']:.3f} {unit}; "
        f"train: get_R={train_hot['OFTConv2d.get_R_stacked']:.3f} {unit}, "
        f"merge_RW={train_hot['OFTConv2d.merge_RW']:.3f} {unit}, "
        f"apply_R={train_hot['OFTConv2d.apply_block_diag_channel']:.3f} {unit}, "
        f"conv2d={train_hot['OFTConv2d.conv2d']:.3f} {unit}, "
        f"conv_backward={train_hot['aten::convolution_backward']:.3f} {unit}",
        flush=True,
    )


def _print_effective_block_sizes(model: torch.nn.Module) -> None:
    c = Counter()
    for m in model.modules():
        if hasattr(m, "block_size") and hasattr(m, "num_blocks"):
            c[int(getattr(m, "block_size"))] += 1
    if c:
        items = ", ".join(f"{k}:{v}" for k, v in sorted(c.items()))
        print(f"effective_block_sizes_per_conv = {{{items}}}", flush=True)


def _input_spec(dataset: str, batch_size: int) -> tuple[int, int, int]:
    if dataset == "octmnist":
        return 4, 224, batch_size
    return 10, 32, batch_size


def _set_oft_apply_on_activations(model: torch.nn.Module, enabled: bool) -> None:
    n = 0
    for m in model.modules():
        if isinstance(m, OFTConv2d):
            m.apply_on_activations = enabled
            n += 1
    if n:
        path = "activations" if enabled else "merged_RW"
        print(f"OFT path={path}  wrapped_convs={n}", flush=True)


def _build_adapted(
    args: argparse.Namespace,
    device: torch.device,
    block_size: int,
    adaptation: Adaptation,
    apply_on_activations: bool,
) -> torch.nn.Module:
    num_classes, _, _ = _input_spec(args.dataset, args.batch_size)
    model = build_model(num_classes=num_classes, dataset=args.dataset)
    colora_rank = None if args.colora_rank <= 0 else args.colora_rank
    apply_adaptation(
        model,
        adaptation,
        oft_block_size=block_size,
        oft_neumann_terms=args.oft_neumann_terms,
        random_block_size=args.random_block_size if adaptation == "randomft" else block_size,
        blockft_block_size=args.blockft_block_size if adaptation == "blockft" else block_size,
        colora_order="dw_pw",
        colora_rank=colora_rank,
        colora_delta_bias=False,
        adapt_last_conv_layers=args.adapt_last_conv_layers,
        peft_prefix_full=args.peft_prefix_full,
    )
    model = model.to(device)
    if adaptation in ("oft", "oftv2"):
        _set_oft_apply_on_activations(model, apply_on_activations)
    return model


def bench_train_step(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    warmup: int,
    iters: int,
) -> float:
    model.train()
    opt = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad], lr=0.01, momentum=0.9
    )
    for _ in range(warmup):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / max(iters, 1) * 1000.0


def profile_forward_only(
    model: torch.nn.Module,
    x: torch.Tensor,
    device: torch.device,
    warmup: int,
    active: int,
    chrome_prefix: str,
    block_size: int,
) -> dict[str, float]:
    model.eval()
    for _ in range(warmup):
        with torch.no_grad():
            model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()

    with torch.profiler.profile(
        activities=_activities(device),
        record_shapes=False,
        with_stack=False,
        profile_memory=False,
    ) as prof:
        for _ in range(active):
            with torch.no_grad():
                model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()

    _print_table(
        "FORWARD ONLY (no grad) — сравни OFTConv2d.conv2d / get_R_stacked / apply_block_diag_channel "
        "с aten::convolution / linalg / matmul",
        prof,
        device,
    )
    if chrome_prefix:
        _export_chrome(prof, f"{chrome_prefix}_b{block_size}_forward.json")
    return _collect_hotspots(prof, device)


def profile_train_step(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    warmup: int,
    active: int,
    chrome_prefix: str,
    block_size: int,
) -> dict[str, float]:
    model.train()
    opt = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad], lr=0.01, momentum=0.9
    )
    scaler = torch.cuda.amp.GradScaler() if use_amp and device.type == "cuda" else None

    for _ in range(warmup):
        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()

    with torch.profiler.profile(
        activities=_activities(device),
        record_shapes=False,
        with_stack=False,
        profile_memory=False,
    ) as prof:
        for _ in range(active):
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    logits = model(x)
                    loss = F.cross_entropy(logits, y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                logits = model(x)
                loss = F.cross_entropy(logits, y)
                loss.backward()
                opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize()

    _print_table(
        "TRAIN STEP (forward + backward + optimizer) — backward часто доминирует; "
        "ищи ConvBackward / linalg / OFTConv2d.*",
        prof,
        device,
    )
    if chrome_prefix:
        _export_chrome(prof, f"{chrome_prefix}_b{block_size}_train.json")
    return _collect_hotspots(prof, device)


def _parse_block_sizes(args: argparse.Namespace) -> list[int]:
    if args.block_size_sweep.strip():
        vals = []
        for token in args.block_size_sweep.split(","):
            t = token.strip()
            if not t:
                continue
            b = int(t)
            if b <= 0:
                raise ValueError(f"block size must be positive, got {b}")
            vals.append(b)
        if not vals:
            raise ValueError("--block-size-sweep provided but empty")
        return vals
    if args.oft_block_size <= 0:
        raise ValueError(f"oft_block_size must be positive, got {args.oft_block_size}")
    return [args.oft_block_size]


def run_once(args: argparse.Namespace, device: torch.device, block_size: int) -> None:
    adaptation: Adaptation = args.adaptation  # type: ignore[assignment]
    model = _build_adapted(args, device, block_size, adaptation, args.oft_apply_on_activations)
    n_params = count_trainable_params(model)
    extra = ""
    if adaptation in ("oft", "oftv2"):
        extra = f"  oft_block_size={block_size}"
        if adaptation == "oftv2":
            extra += f"  oft_neumann_terms={args.oft_neumann_terms}"
        extra += f"  apply_on_activations={args.oft_apply_on_activations}"
    elif adaptation == "randomft":
        extra = f"  random_block_size={args.random_block_size}"
    elif adaptation == "blockft":
        extra = f"  blockft_block_size={args.blockft_block_size}"
    print(
        f"\ndevice={device}  dataset={args.dataset}  adaptation={adaptation}{extra}  "
        f"trainable_params={n_params:,}",
        flush=True,
    )
    _print_effective_block_sizes(model)

    num_classes, spatial, _ = _input_spec(args.dataset, args.batch_size)
    torch.manual_seed(0)
    x = torch.randn(args.batch_size, 3, spatial, spatial, device=device)
    y = torch.randint(0, num_classes, (args.batch_size,), device=device)

    prefix = args.chrome_prefix.strip()
    fwd_hot = profile_forward_only(model, x, device, args.warmup, args.active, prefix, block_size)
    train_hot = profile_train_step(model, x, y, device, args.amp, args.warmup, args.active, prefix, block_size)
    _print_hotspot_summary(block_size, fwd_hot, train_hot, device)
    wall = bench_train_step(model, x, y, device, args.warmup, args.bench_iters)
    print(f"[wall] train_step={wall:.2f} ms  (warmup={args.warmup}, iters={args.bench_iters})", flush=True)


def run_compare(args: argparse.Namespace, device: torch.device, block_size: int) -> None:
    num_classes, spatial, _ = _input_spec(args.dataset, args.batch_size)
    torch.manual_seed(0)
    x = torch.randn(args.batch_size, 3, spatial, spatial, device=device)
    y = torch.randint(0, num_classes, (args.batch_size,), device=device)

    rows: list[tuple[str, int, float]] = []
    configs: list[tuple[str, Adaptation, bool]] = [
        ("full", "full", False),
        ("oft-merge (default)", "oft", False),
        ("oftv2-merge", "oftv2", False),
        ("oft-apply-on-activations (old)", "oft", True),
    ]
    print(
        f"\n=== COMPARE train step  dataset={args.dataset}  "
        f"input={args.batch_size}x3x{spatial}x{spatial}  oft_block_size={block_size} ===",
        flush=True,
    )
    for label, adaptation, on_act in configs:
        model = _build_adapted(args, device, block_size, adaptation, on_act)
        n_params = count_trainable_params(model)
        _print_effective_block_sizes(model)
        wall = bench_train_step(model, x, y, device, args.warmup, args.bench_iters)
        rows.append((label, n_params, wall))
        print(f"  {label:32s}  params={n_params:>10,}  {wall:8.2f} ms/step", flush=True)
        if adaptation == "oft" and not on_act:
            train_hot = profile_train_step(
                model, x, y, device, args.amp, args.warmup, args.active, "", block_size
            )
            fwd_hot = {k: 0.0 for k in train_hot}
            _print_hotspot_summary(block_size, fwd_hot, train_hot, device)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    full_ms = next(w for name, _, w in rows if name == "full")
    print("\n=== SUMMARY (vs full FT) ===", flush=True)
    for label, n_params, wall in rows:
        rel = wall / full_ms if full_ms > 0 else float("nan")
        print(
            f"  {label:32s}  params={n_params:>10,}  {wall:8.2f} ms/step  ({rel:.2f}× full)",
            flush=True,
        )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    if args.amp and device.type != "cuda":
        print("warning: --amp ignored without CUDA", flush=True)
        args.amp = False

    block_sizes = _parse_block_sizes(args)
    if args.compare:
        for b in block_sizes:
            run_compare(args, device, b)
        return
    if args.adaptation not in ("oft", "oftv2", "randomft", "blockft") and len(block_sizes) > 1:
        raise ValueError("--block-size-sweep is only meaningful for adaptation oft/oftv2")
    for b in block_sizes:
        run_once(args, device, b)

    if args.chrome_prefix.strip():
        print(
            "\nОткрой в Chrome: chrome://tracing → Load → выбери *_b<block>_forward.json и *_b<block>_train.json.",
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
