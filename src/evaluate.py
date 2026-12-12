import time

import numpy as np
import torch


@torch.no_grad()
def predict_all(model, loader, device):
    """Renvoie (étiquettes vraies, prédictions) sur tout un DataLoader."""
    model.eval()
    ys, preds = [], []
    for x, y in loader:
        out = model(x.to(device))
        preds.append(out.argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(preds).numpy()


def confusion_matrix(y_true, y_pred, n_classes=10):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


@torch.no_grad()
def inference_time_ms(model, device, n_runs=200):
    """Temps moyen de prédiction pour UNE image (cas de la démo temps réel)."""
    model.eval()
    x = torch.randn(1, 1, 28, 28, device=device)
    for _ in range(20):                      # échauffement
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_runs * 1000