"""Planches-contacts du dataset pour verification visuelle."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

df = pd.read_csv("data/manifest.csv")


def label_of(src: str) -> str:
    if "/true/" in src:
        return "true"
    if "/false/" in src:
        return "false"
    return "autre"


df["label"] = df["source"].apply(label_of)
print(df.groupby(["split", "label"]).size())


def grid(sub, title, out, n=32, cols=8):
    sub = sub.sample(min(n, len(sub)), random_state=0)
    rows = (len(sub) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.6))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), sub.iterrows()):
        ax.imshow(Image.open(Path("data/processed") / r["split"] / r["file"]))
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


Path("results").mkdir(exist_ok=True)
for lab in df["label"].unique():
    grid(df[df["label"] == lab], f"Echantillon - label={lab}", f"results/apercu_{lab}.png")
print("Planches enregistrees dans results/")
