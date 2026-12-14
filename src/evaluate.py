"""Evaluation unifiee sur le jeu de test : memes masques pour toutes les methodes."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from src.baseline import METHODS, inpaint
from src.masks import KINDS, RATIOS, apply_mask, make_mask, mask_seed
from src.metrics import lpips_score, psnr, ssim


def load_gan(ckpt, device):
    from src.gan import Generator
    ck = torch.load(ckpt, map_location=device)
    G = Generator(ck["cfg"]["base"]).to(device)
    G.load_state_dict(ck["G"])
    print(f"GAN charge : epoch {ck.get('epoch')}")
    return G.eval()


@torch.no_grad()
def gan_predict(G, img, mask, device):
    x = torch.from_numpy(img).permute(2, 0, 1).float().div(127.5).sub(1).unsqueeze(0).to(device)
    m = torch.from_numpy(mask).float()[None, None].to(device)
    out = G(x, m) * m + x * (1 - m)
    return ((out[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()


def predict_all(img, m, G, device):
    preds = {name: inpaint(img, m, flag) for name, flag in METHODS.items()}
    if G is not None:
        preds["gan"] = gan_predict(G, img, m, device)
    return preds


def run(ckpt, split="test", out_dir="results"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    G = load_gan(ckpt, device) if ckpt else None
    files = sorted((Path("data/processed") / split).glob("*.png"))
    rows = []
    for path in tqdm(files, desc=f"evaluation {split}"):
        img = np.array(Image.open(path).convert("RGB"))
        for kind in KINDS:
            for ratio in RATIOS:
                m = make_mask(kind, ratio, img.shape[0], mask_seed(path.name, kind, ratio))
                for name, pred in predict_all(img, m, G, device).items():
                    rows.append({"file": path.name, "method": name, "kind": kind, "ratio": ratio,
                                 "psnr": psnr(img, pred), "psnr_masked": psnr(img, pred, m),
                                 "ssim": ssim(img, pred), "lpips": lpips_score(img, pred)})
    df = pd.DataFrame(rows)
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    df.to_csv(out / "eval_metrics.csv", index=False)
    summary = (df.groupby(["method", "kind", "ratio"])[["psnr", "psnr_masked", "ssim", "lpips"]]
                 .mean().round(3))
    summary.to_csv(out / "eval_summary.csv")
    pd.set_option("display.width", 200)
    print(summary)
    return G, device


def examples(G, device, split="test", out_dir="results",
             cases=(("irregular", 0.20), ("central", 0.40)), n=3):
    files = sorted((Path("data/processed") / split).glob("*.png"))[:n]
    names = ["original", "masque", "telea"] + (["gan"] if G is not None else [])
    fig, axes = plt.subplots(len(files) * len(cases), len(names),
                             figsize=(2 * len(names), 2 * len(files) * len(cases)))
    r = 0
    for path in files:
        img = np.array(Image.open(path).convert("RGB"))
        for kind, ratio in cases:
            m = make_mask(kind, ratio, img.shape[0], mask_seed(path.name, kind, ratio))
            preds = predict_all(img, m, G, device)
            panels = [img, apply_mask(img, m), preds["telea"]] + ([preds["gan"]] if G is not None else [])
            for ax, title, im in zip(axes[r], names, panels):
                ax.imshow(im)
                ax.set_title(f"{title} ({kind} {int(ratio * 100)}%)" if title == "masque" else title,
                             fontsize=7)
                ax.axis("off")
            r += 1
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "eval_exemples.png", dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="checkpoint du GAN (best.pt)")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    G, device = run(a.ckpt, a.split)
    examples(G, device, a.split)
    print("Enregistre : results/eval_metrics.csv, eval_summary.csv, eval_exemples.png")