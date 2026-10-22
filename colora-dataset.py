import contextlib
import io

from torch.utils.data import DataLoader
import torchvision.transforms as transforms


def _import_octmnist():
    """
    medmnist may print noisy optional-dependency warnings (e.g. pandas/NumPy ABI)
    even when OCTMNIST loading works. Suppress stderr during import.
    """
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        from medmnist import OCTMNIST  # type: ignore
    return OCTMNIST

# Трансформации (как в статье CoLoRA — Resize 224)
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])  # OCTMNIST ч/б
])

# Загрузка датасета
OCTMNIST = _import_octmnist()
train_dataset = OCTMNIST(split='train', transform=transform, download=True)
val_dataset = OCTMNIST(split='val', transform=transform, download=True)
test_dataset = OCTMNIST(split='test', transform=transform, download=True)

print(f"Train size: {len(train_dataset)}")
print(f"Val size: {len(val_dataset)}")
print(f"Test size: {len(test_dataset)}")

# DataLoader
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)