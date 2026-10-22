# OFT for convolutional networks

Fine-tune ImageNet-pretrained **ResNet-18** with orthogonal adapters (OFT / OFTv2) and baselines.

## Setup

Python 3.10+ (developed with 3.12). GPU recommended.

```bash
# install torch/torchvision for your CUDA, then:
pip install -r requirements.txt
```

Datasets download themselves into `./data` (not in git):

- CIFAR-10 via torchvision
- OCTMNIST via `medmnist` (needs `pip install medmnist`)

## Train

```bash
# Full fine-tuning
python3 train_resnet18_cifar10.py --dataset cifar10 --adaptation full --seed 42
python3 train_resnet18_cifar10.py --dataset octmnist --adaptation full --seed 42

# OFT (block size 64; default 8 is a smaller ablation)
python3 train_resnet18_cifar10.py --dataset cifar10 --adaptation oft --oft-block-size 64 --seed 42
python3 train_resnet18_cifar10.py --dataset octmnist --adaptation oft --oft-block-size 64 --seed 42
```

Other `--adaptation`: `oftv2`, `randomft`, `blockft`, `colora`.

Useful flags:

| flag | meaning |
|------|---------|
| `--subset-fraction 0.1` | fraction of train (few-shot curves) |
| `--adapt-last-conv-layers k` | adapters / FT only on last k convs |
| `--epochs 100 --batch-size 128 --lr 0.1` | defaults |
| `--save-path ckpt/best.pt` | save best **val** checkpoint |
| `--seed 42` | reproducibility |

**Metrics:** compare methods on **val acc** (logged each epoch, `best`). CIFAR `val` is the official 10k test split. OCTMNIST has a real val split; after the last epoch the script also prints **`final test_acc`** (last-epoch weights, not the best checkpoint unless you reload `--save-path`).

## Profile (OFT vs full wall-clock)

```bash
python3 profile_oft_resnet.py --compare --dataset cifar10 --batch-size 128 --oft-block-size 64
python3 profile_oft_resnet.py --compare --dataset octmnist --batch-size 32 --oft-block-size 64
```

OFT train path merges `R` into the conv kernel (one `conv2d`, same spatial cost as full FT).

## Plots

Edit `RESULTS` in `plot_subset_accuracy.py`, then:

```bash
python3 plot_subset_accuracy.py --no-show
```

## Layout

| file | role |
|------|------|
| `train_resnet18_cifar10.py` | training entry point |
| `oft_conv_adapters.py` | OFT, OFTv2, RandomFT, BlockFT |
| `colora_conv.py` | CoLoRA baseline |
| `classification_datasets.py` | CIFAR-10 / OCTMNIST loaders |
| `profile_oft_resnet.py` | step profiler + `--compare` |
| `plot_subset_accuracy.py` | accuracy vs subset fraction |
| `colora-dataset.py` | small OCTMNIST sanity helper |
