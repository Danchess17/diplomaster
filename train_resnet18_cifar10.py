#!/usr/bin/env python3
"""
Fine-tune ImageNet-pretrained ResNet-18 on classification datasets.

Datasets (--dataset):
  cifar10  — 32×32, stem: conv1 3×3 stride 1 + padding 1, maxpool removed.
  octmnist — MedMNIST v2 OCTMNIST (CoLoRA): 224×224, 1ch→3ch, ImageNet stem (default ResNet-18).
             Train is imbalanced; use --balance-train-classes (default) to cap each class to the
             rarest class count (first k per class in dataset order, as in the paper).

Requires `pip install medmnist` for octmnist.

Adaptation methods (--adaptation):
  full   — train all weights (default)
  oft      — block-orthogonal OFT on each Conv2d (R merged into kernel; one conv)
  oftv2    — OFT with Cayley–Neumann blocks
  randomft — block-diagonal M = I + U (matched params, not orthogonal; ablation vs OFT)
  blockft  — full b×b matrix per block (b² params; not orthogonal)
  colora   — CoLoRA separable residual on each Conv2d (see colora_conv)

--adapt-last-conv-layers k (PEFT): последние k свёрток — адаптеры; первые n−k — без адаптера
  (по умолчанию заморожены). С --peft-prefix-full первые n−k — полный файнтюн nn.Conv2d.

--adapt-last-conv-layers (full): train только последних k Conv2d (+ fc).
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models

from classification_datasets import build_cifar10_loaders, build_octmnist_loaders

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover

    def tqdm(it, **_kwargs):
        return it


from colora_conv import CoLoRAConv2d
from oft_conv_adapters import (
    BlockFTConv2d,
    OFTConv2d,
    OFTv2Conv2d,
    RandomFTConv2d,
    effective_peft_block_size,
    register_oft_batched_cayley,
)

Adaptation = Literal["full", "oft", "oftv2", "randomft", "blockft", "colora"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(num_classes: int, dataset: str) -> nn.Module:
    w = models.ResNet18_Weights.IMAGENET1K_V1
    m = models.resnet18(weights=w)
    if dataset == "cifar10":
        m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def _wrap_conv2d(
    conv: nn.Conv2d,
    adaptation: Adaptation,
    oft_block_size: int,
    oft_neumann_terms: int,
    random_block_size: int,
    blockft_block_size: int,
    colora_order: Literal["dw_pw", "pw_dw"],
    colora_rank: int | None,
    colora_delta_bias: bool,
) -> nn.Module:
    if conv.groups != 1:
        raise ValueError(f"Grouped Conv2d not supported for adaptation: groups={conv.groups}")
    c_out = conv.weight.shape[0]
    if adaptation == "oft":
        eff = effective_peft_block_size(oft_block_size, c_out)
        return OFTConv2d(conv, block_size=eff, mode="exact")
    if adaptation == "oftv2":
        eff = effective_peft_block_size(oft_block_size, c_out)
        return OFTv2Conv2d(
            conv,
            block_size=eff,
            neumann_terms=oft_neumann_terms,
        )
    if adaptation == "randomft":
        eff = effective_peft_block_size(random_block_size, c_out)
        return RandomFTConv2d(conv, block_size=eff)
    if adaptation == "blockft":
        eff = effective_peft_block_size(blockft_block_size, c_out)
        return BlockFTConv2d(conv, block_size=eff)
    if adaptation == "colora":
        return CoLoRAConv2d(
            conv,
            order=colora_order,
            rank=colora_rank,
            learn_delta_bias=colora_delta_bias,
        )
    raise ValueError(adaptation)


def collect_conv2d_slots(module: nn.Module) -> list[tuple[nn.Module, str, nn.Conv2d]]:
    """Depth-first order of Conv2d (groups==1) as registered in the module tree (stem → … → head)."""
    slots: list[tuple[nn.Module, str, nn.Conv2d]] = []
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv2d):
            if child.groups != 1:
                raise ValueError(
                    f"Grouped Conv2d not supported: {type(module).__name__}.{name} groups={child.groups}"
                )
            slots.append((module, name, child))
        else:
            slots.extend(collect_conv2d_slots(child))
    return slots


def _active_conv_indices(n_conv: int, adapt_last: int) -> set[int]:
    """If adapt_last <= 0 or >= n_conv, all indices; else last adapt_last indices."""
    if adapt_last <= 0 or adapt_last >= n_conv:
        return set(range(n_conv))
    return set(range(n_conv - adapt_last, n_conv))


def apply_adaptation(
    model: nn.Module,
    adaptation: Adaptation,
    oft_block_size: int,
    oft_neumann_terms: int,
    random_block_size: int,
    blockft_block_size: int,
    colora_order: Literal["dw_pw", "pw_dw"],
    colora_rank: int | None,
    colora_delta_bias: bool,
    adapt_last_conv_layers: int,
    peft_prefix_full: bool = False,
) -> tuple[int, int]:
    """
    In-place. Returns (n_adapter_wrapped, n_conv_total).

    adapt_last_conv_layers (k):
      0 — все свёртки в «активной» зоне;
      k>0 — последние k свёрток в порядке collect_conv2d_slots.

    PEFT (oft / oftv2 / randomft / blockft / colora), k in (0, n):
      - последние k слотов получают адаптер (предобученное ядро заморожено в буфере);
      - первые n−k: по умолчанию обычный Conv2d с requires_grad=False;
      - если peft_prefix_full=True: первые n−k — обычный Conv2d с полным файнтюном
        (requires_grad=True на weight/bias).

    adaptation=full: адаптеров нет; k задаёт, сколько последних Conv2d тренировать (остальные frozen).
    """
    slots = collect_conv2d_slots(model)
    n = len(slots)
    active = _active_conv_indices(n, adapt_last_conv_layers)

    if adaptation == "full":
        for i, (_parent, _name, conv) in enumerate(slots):
            train = i in active
            conv.requires_grad_(train)
            if conv.bias is not None:
                conv.bias.requires_grad_(train)
        return (0, n)

    replaced = 0
    for i, (parent, name, conv) in enumerate(slots):
        if i in active:
            wrapped = _wrap_conv2d(
                conv,
                adaptation,
                oft_block_size,
                oft_neumann_terms,
                random_block_size,
                blockft_block_size,
                colora_order,
                colora_rank,
                colora_delta_bias,
            )
            setattr(parent, name, wrapped)
            replaced += 1
        else:
            if peft_prefix_full:
                conv.requires_grad_(True)
                if conv.bias is not None:
                    conv.bias.requires_grad_(True)
            else:
                conv.requires_grad_(False)
                if conv.bias is not None:
                    conv.bias.requires_grad_(False)
    if adaptation in ("oft", "oftv2"):
        register_oft_batched_cayley(model)
    return (replaced, n)


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _batch_targets(y: torch.Tensor) -> torch.Tensor:
    """MedMNIST may return labels shaped (B, 1)."""
    y = y.long()
    if y.dim() > 1:
        y = y.squeeze(-1)
    return y.view(-1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    show_progress: bool = False,
    desc: str = "val",
) -> tuple[float, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    it = tqdm(loader, desc=desc, leave=False, ncols=100) if show_progress else loader
    for x, y in it:
        x = x.to(device, non_blocking=True)
        y = _batch_targets(y.to(device, non_blocking=True))
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return loss_sum / total, correct / total


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler | None,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    show_progress: bool = False,
    epoch: int = 1,
    total_epochs: int = 1,
    log_torch_compile_hint: bool = False,
) -> tuple[float, float]:
    model.train()
    loss_sum = 0.0
    correct = 0
    total = 0
    it = loader
    if show_progress:
        it = tqdm(
            loader,
            desc=f"train ep {epoch}/{total_epochs}",
            leave=True,
            ncols=100,
        )
    first_batch = True
    for x, y in it:
        if log_torch_compile_hint and first_batch:
            print(
                "torch.compile: первый train-батч (forward+backward) — "
                "идёт компиляция графа; tqdm может долго стоять на 0/N — это нормально.",
                flush=True,
            )
        x = x.to(device, non_blocking=True)
        y = _batch_targets(y.to(device, non_blocking=True))
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
        scheduler.step()
        loss_sum += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
        if show_progress and hasattr(it, "set_postfix"):
            it.set_postfix(loss=f"{loss_sum / total:.4f}", acc=f"{correct / total:.4f}")
        if log_torch_compile_hint and first_batch:
            print("torch.compile: первый train-батч завершён — дальше шаги обычно идут быстрее.", flush=True)
            first_batch = False
        elif first_batch:
            first_batch = False
    return loss_sum / total, correct / total


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ResNet-18 (ImageNet) fine-tune on classification datasets")
    p.add_argument(
        "--dataset",
        type=str,
        default="cifar10",
        choices=("cifar10", "octmnist"),
        help="Dataset name: cifar10 (10 classes) or octmnist / MedMNIST v2 OCTMNIST (4 classes)",
    )
    p.add_argument(
        "--data-root",
        type=str,
        default="./data",
        help="Download/cache root (CIFAR-10 or MedMNIST files under this directory)",
    )
    p.add_argument(
        "--balance-train-classes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Only for --dataset octmnist: build class-balanced train by taking k=min(class counts) "
            "examples per class (first k per class in dataset order, CoLoRA-style). "
            "Use --no-balance-train-classes for the full imbalanced train set."
        ),
    )
    p.add_argument("--subset-fraction", type=float, default=1.0, help="Fraction of train set (0,1]; 1.0 = all")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1, help="SGD learning rate (cosine decay)")
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action="store_true", help="Use automatic mixed precision on CUDA")
    p.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars for train/val batches",
    )
    p.add_argument("--save-path", type=str, default="", help="If set, save best checkpoint here")
    p.add_argument(
        "--adaptation",
        type=str,
        default="full",
        choices=("full", "oft", "oftv2", "randomft", "blockft", "colora"),
        help="PEFT method for all Conv2d layers (fc stays full); full = standard fine-tune",
    )
    p.add_argument(
        "--oft-block-size",
        type=int,
        default=8,
        help=(
            "OFT / OFTv2 requested block size. If a layer does not divide by this value, "
            "it falls back to the largest valid divisor <= requested "
            "(ResNet-18 out_channels: 64,128,256,512)."
        ),
    )
    p.add_argument(
        "--oft-neumann-terms",
        type=int,
        default=5,
        help="OFTv2: Neumann series terms for Cayley approximation",
    )
    p.add_argument(
        "--random-block-size",
        type=int,
        default=8,
        help=(
            "RandomFT: requested block size (same per-layer fallback as --oft-block-size). "
            "M = I + strict_upper(block_params), b(b-1)/2 params per block (matched to OFT)."
        ),
    )
    p.add_argument(
        "--blockft-block-size",
        type=int,
        default=8,
        help=(
            "BlockFT: requested block size (per-layer fallback as --oft-block-size). "
            "Full b×b matrix per block (b² trainable params per block), init M=I."
        ),
    )
    p.add_argument(
        "--colora-order",
        type=str,
        default="dw_pw",
        choices=("dw_pw", "pw_dw"),
        help="CoLoRA: depthwise-pointwise vs pointwise-depthwise",
    )
    p.add_argument(
        "--colora-rank",
        type=int,
        default=0,
        help="CoLoRA 1x1 bottleneck rank; 0 = full Cin->Cout pointwise",
    )
    p.add_argument(
        "--colora-delta-bias",
        action="store_true",
        help="CoLoRA: learn per-output-channel delta bias on the adapter branch",
    )
    p.add_argument(
        "--adapt-last-conv-layers",
        type=int,
        default=0,
        help=(
            "PEFT: k = число последних свёрток с адаптером; первые n−k без адаптера "
            "(по умолчанию заморожены; см. --peft-prefix-full). "
            "0 = адаптер на всех n свёртках. "
            "full: без адаптеров — train последних k свёрток, остальные frozen."
        ),
    )
    p.add_argument(
        "--peft-prefix-full",
        action="store_true",
        help=(
            "Только с oft/oftv2/randomft/blockft/colora: первые n−k свёрток — обычный полный файнтюн Conv2d; "
            "последние k — замороженное ядро + адаптер. Иначе префикс без адаптера заморожен."
        ),
    )
    p.add_argument(
        "--torch-compile",
        action="store_true",
        help="torch.compile(model) after moving to device (PyTorch 2+; first epoch slower)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pin = device.type == "cuda"
    pw = args.workers > 0
    test_set = None
    ds_meta: dict = {}

    if args.dataset == "cifar10":
        train_set, val_set, num_classes = build_cifar10_loaders(
            args.data_root,
            args.batch_size,
            args.workers,
            pin,
            args.subset_fraction,
            args.seed,
        )
        n_train = len(train_set)
        print(
            f"dataset=cifar10  train samples: {n_train} "
            f"(subset_fraction={args.subset_fraction})  num_classes={num_classes}",
            flush=True,
        )
    elif args.dataset == "octmnist":
        balance = bool(args.balance_train_classes)
        train_set, val_set, test_set, num_classes, ds_meta = build_octmnist_loaders(
            args.data_root,
            args.batch_size,
            args.workers,
            pin,
            balance_train=balance,
            subset_fraction=args.subset_fraction,
            seed=args.seed,
        )
        print(
            f"dataset=octmnist  num_classes={num_classes}  "
            f"balance_train_classes={balance}  train_size={len(train_set)}",
            flush=True,
        )
        if ds_meta:
            print(
                f"  train_full_size={ds_meta.get('train_full_size')}  "
                f"train_class_counts={ds_meta.get('train_class_counts')}  "
                f"balanced_per_class_k={ds_meta.get('balanced_per_class_k')}",
                flush=True,
            )
    else:
        raise ValueError(args.dataset)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=pin,
        persistent_workers=pw,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=pin,
        persistent_workers=pw,
    )

    model = build_model(num_classes=num_classes, dataset=args.dataset)
    adaptation = args.adaptation
    assert adaptation in ("full", "oft", "oftv2", "randomft", "blockft", "colora")
    if args.peft_prefix_full and adaptation == "full":
        print(
            "warning: --peft-prefix-full applies only to oft/oftv2/randomft/blockft/colora; ignored for full",
            flush=True,
        )
    colora_rank: int | None = None if args.colora_rank <= 0 else args.colora_rank
    n_adapt, n_conv = apply_adaptation(
        model,
        adaptation,
        oft_block_size=args.oft_block_size,
        oft_neumann_terms=args.oft_neumann_terms,
        random_block_size=args.random_block_size,
        blockft_block_size=args.blockft_block_size,
        colora_order=args.colora_order,
        colora_rank=colora_rank,
        colora_delta_bias=args.colora_delta_bias,
        adapt_last_conv_layers=args.adapt_last_conv_layers,
        peft_prefix_full=args.peft_prefix_full and adaptation != "full",
    )
    k_last = args.adapt_last_conv_layers
    if adaptation == "full":
        n_train_conv = n_conv if k_last <= 0 or k_last >= n_conv else k_last
        print(
            f"adaptation=full  conv_total={n_conv}  train_last_conv_layers={n_train_conv}  "
            f"trainable_params={count_trainable_params(model):,}",
            flush=True,
        )
    else:
        pf = bool(args.peft_prefix_full)
        n_plain = n_conv - n_adapt
        print(
            f"adaptation={adaptation}  peft_prefix_full={pf}  conv_total={n_conv}  "
            f"plain_conv_prefix={n_plain} ({'full_ft' if pf else 'frozen'})  "
            f"adapter_suffix={n_adapt}  k={k_last}  trainable_params={count_trainable_params(model):,}",
            flush=True,
        )
    model = model.to(device)
    if args.torch_compile:
        if not hasattr(torch, "compile"):
            raise RuntimeError("torch.compile requires PyTorch 2.x")
        model = torch.compile(model, mode="reduce-overhead")
        print(
            "torch.compile enabled (mode=reduce-overhead). "
            "До конца первого train-батча tqdm может показывать 0/N без движения — идёт компиляция.",
            flush=True,
        )

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        nesterov=True,
    )
    steps_per_epoch = max(1, len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * steps_per_epoch)
    # Step per iteration for cosine across whole training (common for CIFAR)
    scaler = torch.cuda.amp.GradScaler() if args.amp and device.type == "cuda" else None

    show_pbar = not args.no_progress
    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            scaler,
            scheduler,
            show_progress=show_pbar,
            epoch=epoch,
            total_epochs=args.epochs,
            log_torch_compile_hint=args.torch_compile and epoch == 1,
        )

        val_loss, val_acc = evaluate(
            model,
            val_loader,
            device,
            show_progress=show_pbar,
            desc=f"val ep {epoch}/{args.epochs}",
        )
        if val_acc > best_acc:
            best_acc = val_acc
            if args.save_path:
                os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
                torch.save(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "val_acc": val_acc,
                        "args": vars(args),
                    },
                    args.save_path,
                )

        print(
            f"epoch {epoch:03d}  train_loss {train_loss:.4f}  train_acc {train_acc:.4f}  "
            f"val_loss {val_loss:.4f}  val_acc {val_acc:.4f}  best {best_acc:.4f}",
            flush=True,
        )

    print(f"done. best val acc: {best_acc:.4f}", flush=True)

    if args.dataset == "octmnist" and test_set is not None:
        test_loader = DataLoader(
            test_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=pin,
            persistent_workers=pw,
        )
        te_loss, te_acc = evaluate(
            model,
            test_loader,
            device,
            show_progress=show_pbar,
            desc="test (final)",
        )
        print(f"final test_loss {te_loss:.4f}  test_acc {te_acc:.4f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
