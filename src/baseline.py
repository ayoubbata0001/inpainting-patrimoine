"""Baseline : inpainting OpenCV (Telea, Navier-Stokes) sur le jeu de test."""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.masks import KINDS, RATIOS, apply_mask, make_mask, mask_seed
from src.metrics import psnr, ssim

METHODS = {"telea": cv2.INPAINT_TELEA, "navier_stokes": cv2.INPAINT_NS}


def inpaint(img_rgb, mask, flag, radius=3):
    masked = apply_mask(img_rgb, mask)  # le contenu masque n'est jamais utilise
    bgr = cv2.cvtColor(masked, cv2.COLOR_RGB2BGR)
    out = cv2.inpaint(bgr, mask.astype(np.uint8), radius, flag)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def run(split="test", radius=3):
    files = sorted((Path("data/processed") / split).glob("*.png"))
    rows = []
    for path in tqdm(files, desc=f"baseline {split}"):
        img = np.array(Image.open(path).convert("RGB"))
        for kind in KINDS:
            for ratio in RATIOS:
                m = make_mask(kind, ratio, img.shape[0], mask_seed(path.name, kind, ratio))
                for name, flag in METHODS.items():
                    pred = inpaint(img, m, flag, radius)
                    rows.append({
                        "file": path.name, "method": name, "kind": kind, "ratio": ratio,
                        "psnr": psnr(img, pred),
                        "psnr_masked": psnr(img, pred, m),
                        "ssim": ssim(img, pred),
                    })
    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/baseline_metrics.csv", index=False)
    summary = (df.groupby(["method", "kind", "ratio"])[["psnr", "psnr_masked", "ssim"]]
                 .mean().round(3))
    summary.to_csv("results/baseline_summary.csv")
    print(summary)
    return df


def examples(split="test", radius=3):
    files = sorted((Path("data/processed") / split).glob("*.png"))[:2]
    cases = [("irregular", 0.20), ("central", 0.40)]
    fig, axes = plt.subplots(len(files) * len(cases), 4, figsize=(8, 2 * len(files) * len(cases)))
    r = 0
    for path in files:
        img = np.array(Image.open(path).convert("RGB"))
        for kind, ratio in cases:
            m = make_mask(kind, ratio, img.shape[0], mask_seed(path.name, kind, ratio))
            panels = [("original", img), (f"{kind} {int(ratio*100)}%", apply_mask(img, m))]
            panels += [(n, inpaint(img, m, f, radius)) for n, f in METHODS.items()]
            for ax, (title, im) in zip(axes[r], panels):
                ax.imshow(im)
                ax.set_title(title, fontsize=8)
                ax.axis("off")
            r += 1
    fig.tight_layout()
    fig.savefig("results/baseline_exemples.png", dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--radius", type=int, default=3)
    a = ap.parse_args()
    run(a.split, a.radius)
    examples(a.split, a.radius)
    print("Enregistre : results/baseline_metrics.csv, baseline_summary.csv, baseline_exemples.png")