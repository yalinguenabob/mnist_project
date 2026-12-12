import json
import sys
import time
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

# Permet d'importer src/ quand on lance : python app/demo.py
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import MNIST_MEAN, MNIST_STD, get_datasets
from src.models import CNN, MLP
from src.train import load_model

device = torch.device("cpu")          # CPU suffit pour une image à la fois
mlp = load_model(MLP(), "mlp", device)
cnn = load_model(CNN(), "cnn", device)
test_set = get_datasets()[2]
HISTORY = json.loads((ROOT / "checkpoints" / "history.json").read_text())


# ---------- Prétraitement du dessin (même format que MNIST) ----------
def extract_gray(sketch):
    """Renvoie une image 2D, trait clair (255) sur fond sombre (0), ou None."""
    if sketch is None:
        return None
    img = sketch["composite"] if isinstance(sketch, dict) else sketch
    if img is None:
        return None
    img = np.asarray(img)
    if img.ndim == 2:
        gray = img.astype(float)
    elif img.shape[2] == 4 and img[..., 3].min() < 255:
        gray = img[..., 3].astype(float)              # fond transparent : l'alpha = le trait
    else:
        gray = img[..., :3].astype(float).mean(axis=2)
        if gray.mean() > 127:                         # fond clair -> on inverse
            gray = 255 - gray
    return gray


def preprocess(gray):
    """Recadre, redimensionne à 20 px, centre par centre de masse dans 28x28."""
    ys, xs = np.where(gray > 30)
    if len(ys) == 0:
        return None
    crop = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8)
    h, w = crop.shape
    scale = 20 / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    small = Image.fromarray(crop).resize((new_w, new_h), Image.LANCZOS)

    canvas = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = np.asarray(small)

    total = canvas.sum()                              # recentrage par centre de masse
    cy = (canvas.sum(axis=1) * np.arange(28)).sum() / total
    cx = (canvas.sum(axis=0) * np.arange(28)).sum() / total
    canvas = np.roll(canvas, (round(13.5 - cy), round(13.5 - cx)), axis=(0, 1))
    return canvas / 255.0                             # valeurs dans [0, 1]


def to_tensor(arr01):
    x = torch.tensor((arr01 - MNIST_MEAN) / MNIST_STD, dtype=torch.float32)
    return x.unsqueeze(0).unsqueeze(0)                # (1, 1, 28, 28)


@torch.no_grad()
def run(model, x):
    t0 = time.perf_counter()
    probs = torch.softmax(model(x), dim=1)[0]
    ms = (time.perf_counter() - t0) * 1000
    return {str(i): float(p) for i, p in enumerate(probs)}, ms


# ---------- Onglet 1 : dessin ----------
def predict_drawing(sketch):
    arr = preprocess(extract_gray(sketch)) if sketch is not None else None
    if arr is None:
        return None, None, None, ""
    x = to_tensor(arr)
    p_mlp, t_mlp = run(mlp, x)
    p_cnn, t_cnn = run(cnn, x)
    vue = Image.fromarray((arr * 255).astype(np.uint8)).resize((112, 112), Image.NEAREST)
    info = f"MLP : {t_mlp:.2f} ms   |   CNN : {t_cnn:.2f} ms"
    return p_mlp, p_cnn, vue, info


# ---------- Onglet 2 : comparatif ----------
def comparison_table():
    return [[nom.upper(), h["params"], f"{h['val_acc'][-1] * 100:.2f} %",
             f"{h['total_time']:.1f} s"] for nom, h in HISTORY.items()]


def comparison_plot():
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for nom, h in HISTORY.items():
        ep = range(1, len(h["val_acc"]) + 1)
        ax[0].plot(ep, h["val_loss"], label=nom.upper())
        ax[1].plot(ep, h["val_acc"], label=nom.upper())
    ax[0].set_title("Perte (validation)")
    ax[1].set_title("Précision (validation)")
    for a in ax:
        a.set_xlabel("Époque")
        a.legend()
    fig.tight_layout()
    return fig


# ---------- Onglet 3 : image aléatoire du jeu de test ----------
def random_test_image():
    i = np.random.randint(len(test_set))
    x, y = test_set[i]
    x = x.unsqueeze(0)
    p_mlp, _ = run(mlp, x)
    p_cnn, _ = run(cnn, x)
    arr = (x[0, 0] * MNIST_STD + MNIST_MEAN).clamp(0, 1).numpy()
    vue = Image.fromarray((arr * 255).astype(np.uint8)).resize((112, 112), Image.NEAREST)
    pm, pc = max(p_mlp, key=p_mlp.get), max(p_cnn, key=p_cnn.get)
    verdict = (f"Vrai chiffre : {y}   |   MLP : {pm} {'✅' if int(pm) == y else '❌'}"
               f"   |   CNN : {pc} {'✅' if int(pc) == y else '❌'}")
    return vue, p_mlp, p_cnn, verdict


# ---------- Interface ----------
with gr.Blocks(title="MNIST : MLP vs CNN") as demo:
    gr.Markdown("# Reconnaissance de chiffres manuscrits : MLP vs CNN")

    with gr.Tab("Dessiner un chiffre"):
        with gr.Row():
            sketch = gr.Sketchpad(label="Dessinez un chiffre (0-9)", canvas_size=(280, 280),
                                  brush=gr.Brush(default_size=18), type="numpy")
            with gr.Column():
                vue = gr.Image(label="Ce que voient les modèles (28x28)", height=130,
                               width=130, interactive=False)
                info = gr.Textbox(label="Temps d'inférence", interactive=False)
        with gr.Row():
            out_mlp = gr.Label(label="MLP", num_top_classes=10)
            out_cnn = gr.Label(label="CNN", num_top_classes=10)
        # Mise à jour en temps réel à chaque trait
        sketch.change(predict_drawing, sketch, [out_mlp, out_cnn, vue, info],
                      show_progress="hidden")

    with gr.Tab("Comparatif"):
        gr.Dataframe(value=comparison_table(), interactive=False,
                     headers=["Modèle", "Paramètres", "Précision (val.)", "Temps d'entraînement"])
        gr.Plot(value=comparison_plot())

    with gr.Tab("Jeu de test"):
        btn = gr.Button("Image de test aléatoire")
        with gr.Row():
            img_test = gr.Image(label="Image", height=130, width=130, interactive=False)
            verdict = gr.Textbox(label="Résultat", interactive=False)
        with gr.Row():
            t_mlp = gr.Label(label="MLP", num_top_classes=5)
            t_cnn = gr.Label(label="CNN", num_top_classes=5)
        btn.click(random_test_image, None, [img_test, t_mlp, t_cnn, verdict])

if __name__ == "__main__":
    demo.launch()