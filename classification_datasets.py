"""
Загрузка датасетов для train_resnet18_cifar10.py.

- cifar10: как раньше (32×32, свой stem у ResNet-18).
- octmnist: MedMNIST v2 OCTMNIST (4 класса), resize 224, 1→3 канала (как в CoLoRA).
  Несбалансированный train: опционально взять по min(частот класса) примеров на класс
  (первые k по порядку датасета внутри каждого класса, как в статье CoLoRA).
"""

from __future__ import annotations

import contextlib
import io
from collections import Counter
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision.transforms as transforms
from torchvision import datasets


def import_octmnist_class():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        from medmnist import OCTMNIST  # type: ignore

    return OCTMNIST


def _dataset_label_array(dataset: Dataset) -> np.ndarray:
    if hasattr(dataset, "labels"):
        return np.asarray(dataset.labels, dtype=np.int64).reshape(-1)
    if hasattr(dataset, "targets"):
        return np.asarray(dataset.targets, dtype=np.int64).reshape(-1)
    raise TypeError(
        f"Cannot read labels from {type(dataset).__name__}; "
        "expected .labels or .targets (MedMNIST / torchvision)."
    )


def balanced_train_indices_by_min_class(labels: np.ndarray) -> tuple[list[int], int, dict[int, int]]:
    """
    Для каждого класса берём первые k индексов в порядке следования в `labels`,
    где k = min_c count(c). Как «первые 7754 из каждого класса» в CoLoRA.
    """
    y = labels.astype(np.int64, copy=False).reshape(-1)
    counts = Counter(int(t) for t in y.tolist())
    k = min(counts.values()) if counts else 0
    if k <= 0:
        return list(range(len(y))), 0, dict(counts)

    taken = {c: 0 for c in counts}
    out: list[int] = []
    for i, lab in enumerate(y.tolist()):
        lab = int(lab)
        if taken[lab] < k:
            out.append(i)
            taken[lab] += 1
        if all(taken[c] >= k for c in counts):
            break
    return out, k, dict(counts)


def _octmnist_transforms() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
            transforms.Lambda(lambda t: t.repeat(3, 1, 1)),
        ]
    )


def build_cifar10_loaders(
    data_root: str,
    batch_size: int,
    workers: int,
    pin_memory: bool,
    subset_fraction: float,
    seed: int,
) -> tuple[Subset | Dataset, Dataset, int]:
    train_base = datasets.CIFAR10(
        root=data_root,
        train=True,
        download=True,
        transform=cifar10_transforms(train=True),
    )
    test_set = datasets.CIFAR10(
        root=data_root,
        train=False,
        download=True,
        transform=cifar10_transforms(train=False),
    )
    train_set = make_train_subset_torchvision(train_base, subset_fraction, seed)
    return train_set, test_set, 10


def make_train_subset_torchvision(
    base: datasets.CIFAR10,
    subset_fraction: float,
    seed: int,
) -> torch.utils.data.Dataset:
    if subset_fraction >= 1.0:
        return base
    if subset_fraction <= 0.0:
        raise ValueError("subset_fraction must be in (0, 1], or use 1.0 for full train")
    n_total = len(base)
    n_keep = max(1, int(round(n_total * subset_fraction)))
    g = torch.Generator()
    g.manual_seed(seed)
    perm = torch.randperm(n_total, generator=g).tolist()
    return Subset(base, perm[:n_keep])


def cifar10_transforms(train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.4914, 0.4822, 0.4465),
                    (0.2470, 0.2435, 0.2616),
                ),
            ]
        )
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465),
                (0.2470, 0.2435, 0.2616),
            ),
        ]
    )


def build_octmnist_loaders(
    data_root: str,
    batch_size: int,
    workers: int,
    pin_memory: bool,
    balance_train: bool,
    subset_fraction: float,
    seed: int,
) -> tuple[Subset | Dataset, Dataset, Dataset, int, dict[str, Any]]:
    OCTMNIST = import_octmnist_class()
    tfm = _octmnist_transforms()
    train_full = OCTMNIST(split="train", root=data_root, download=True, transform=tfm)
    val_set = OCTMNIST(split="val", root=data_root, download=True, transform=tfm)
    test_set = OCTMNIST(split="test", root=data_root, download=True, transform=tfm)

    meta: dict[str, Any] = {
        "train_full_size": len(train_full),
        "balance_train": balance_train,
    }
    labels = _dataset_label_array(train_full)
    counts = Counter(int(t) for t in labels.tolist())
    meta["train_class_counts"] = dict(sorted(counts.items()))

    if balance_train:
        idx, k, _ = balanced_train_indices_by_min_class(labels)
        meta["balanced_per_class_k"] = k
        meta["balanced_train_size"] = len(idx)
        train_set: Subset | Dataset = Subset(train_full, idx)
    else:
        train_set = train_full

    if subset_fraction < 1.0:
        train_set = make_train_subset_generic(train_set, subset_fraction, seed)
        meta["subset_fraction_applied"] = subset_fraction
        meta["train_after_subset"] = len(train_set)

    info = getattr(train_full, "info", None)
    num_classes = int(info.n_classes) if info is not None and hasattr(info, "n_classes") else 4

    return train_set, val_set, test_set, num_classes, meta


def make_train_subset_generic(base: Dataset, subset_fraction: float, seed: int) -> Dataset:
    if subset_fraction >= 1.0:
        return base
    if subset_fraction <= 0.0:
        raise ValueError("subset_fraction must be in (0, 1], or use 1.0 for full train")
    n_total = len(base)
    n_keep = max(1, int(round(n_total * subset_fraction)))
    g = torch.Generator()
    g.manual_seed(seed)
    perm = torch.randperm(n_total, generator=g).tolist()
    return Subset(base, perm[:n_keep])
