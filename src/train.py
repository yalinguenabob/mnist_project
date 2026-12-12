import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from src.utils import count_params

CKPT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"


def _sync(device):
    """Nécessaire pour des temps corrects sur GPU."""
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def evaluate(model, loader, device, criterion=None):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        if criterion is not None:
            total_loss += criterion(out, y).item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        n += x.size(0)
    return total_loss / n, correct / n


def train(model, name, train_loader, val_loader, device, epochs=10, lr=1e-3):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {
        "params": count_params(model),
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [],
        "epoch_time": [],
    }
    best_val = 0.0
    CKPT_DIR.mkdir(exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        _sync(device)
        t0 = time.perf_counter()

        run_loss, correct, n = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            run_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)

        _sync(device)
        dt = time.perf_counter() - t0

        val_loss, val_acc = evaluate(model, val_loader, device, criterion)
        history["train_loss"].append(run_loss / n)
        history["train_acc"].append(correct / n)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["epoch_time"].append(dt)

        if val_acc > best_val:                      # on garde le meilleur modèle
            best_val = val_acc
            torch.save(model.state_dict(), CKPT_DIR / f"{name}.pt")

        print(f"[{name}] époque {epoch:2d}/{epochs} | "
              f"train {run_loss/n:.4f} / {correct/n:.4f} | "
              f"val {val_loss:.4f} / {val_acc:.4f} | {dt:.1f}s")

    history["total_time"] = sum(history["epoch_time"])
    save_history(name, history)
    return history


def save_history(name, history):
    """Fusionne dans history.json pour garder le MLP quand on ajoute le CNN."""
    path = CKPT_DIR / "history.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[name] = history
    path.write_text(json.dumps(data, indent=2))


def load_model(model, name, device):
    model.load_state_dict(torch.load(CKPT_DIR / f"{name}.pt", map_location=device))
    return model.to(device).eval()