from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

# Statistiques de MNIST (moyenne et écart-type des pixels)
MNIST_MEAN, MNIST_STD = 0.1307, 0.3081

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def get_transform():
    """Même transformation à l'entraînement et dans la démo."""
    return transforms.Compose([
        transforms.ToTensor(),                        # [0,255] -> [0,1], forme (1, 28, 28)
        transforms.Normalize(MNIST_MEAN, MNIST_STD),
    ])


def get_datasets(val_size=5_000, seed=42):
    """Renvoie train (55 000), validation (5 000) et test (10 000)."""
    tf = get_transform()
    full_train = datasets.MNIST(DATA_DIR, train=True, download=True, transform=tf)
    test = datasets.MNIST(DATA_DIR, train=False, download=True, transform=tf)

    generator = torch.Generator().manual_seed(seed)
    train, val = random_split(
        full_train, [len(full_train) - val_size, val_size], generator=generator
    )
    return train, val, test


def get_loaders(batch_size=128, val_size=5_000, seed=42, num_workers=0):
    train, val, test = get_datasets(val_size, seed)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val, batch_size=512, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test, batch_size=512, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader


def denormalize(x):
    """Pour afficher une image normalisée."""
    return x * MNIST_STD + MNIST_MEAN