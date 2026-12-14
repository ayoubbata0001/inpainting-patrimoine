"""Evaluation VQ-VAE + PixelCNN sur le jeu de test (memes masques que la baseline et le GAN)."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.baseline import METHODS, inpaint
from src.masks import KINDS, RATIOS, apply_mask, make_mask, mask_seed
from src.metrics import lpips_score, psnr, ssim
from src.vqvae import load_pc, load_split, load_vq, to_float, to_uint8, vq_inpaint


def run(ckpt_dir, split="test", temperature=1.0, batch=75, out_dir="results"):
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vq = load_vq(Path(ckpt_dir) / "vq_best.pt", device)
    pc = load_pc(Path(ckpt_dir) / "pc_best.pt", device)
    x_u8, names = load_split(split)
    rows, div_rows = [], []
    for kind in KINDS:
        for ratio in RATIOS:
            masks = np.stack([make_mask(kind, ratio, 128, mask_seed(n, kind, ratio)) for n in names])
            mt = torch.from_numpy(masks).float().unsqueeze(1)
            outs = []
            for b in tqdm(range(0, len(names), batch), desc=f"{kind} {int(ratio * 100)}%"):
                x = to_float(x_u8[b:b + batch]).to(device)
                outs.append(vq_inpaint(vq, pc, x, mt[b:b + batch].to(device), temperature).cpu())
            out = torch.cat(outs)
            for i, n in enumerate(names):
                img = x_u8[i].permute(1, 2, 0).numpy()
                pred = to_uint8(out[i])
                rows.append({"file": n, "method": "vqvae_pixelcnn", "kind": kind, "ratio": ratio,
                             "psnr": psnr(img, pred), "psnr_masked": psnr(img, pred, masks[i]),
                             "ssim": ssim(img, pred), "lpips": lpips_score(img, pred)})
            # diversite : 4 propositions sur les 25 premieres images
            x = to_float(x_u8[:25]).to(device)
            m = mt[:25].to(device)
            s = torch.stack([vq_inpaint(vq, pc, x, m, temperature) for _ in range(4)])
            d = []
            for a in range(4):
                for b2 in range(a + 1, 4):
                    diff = ((s[a] - s[b2]).abs() * 127.5 * m).sum(dim=(1, 2, 3)) / (m.sum(dim=(1, 2, 3)) * 3)
                    d.append(diff)
            div_rows.append({"kind": kind, "ratio": ratio,
                             "diversite_L1_trou": round(torch.stack(d).mean().item(), 2)})

    df = pd.DataFrame(rows)
    Path(out_dir).mkdir(exist_ok=True)
    df.to_csv(Path(out_dir) / "eval_vq_metrics.csv", index=False)
    summary = df.groupby(["method", "kind", "ratio"])[["psnr", "psnr_masked", "ssim", "lpips"]].mean().round(3)
    summary.to_csv(Path(out_dir) / "eval_vq_summary.csv")
    pd.DataFrame(div_rows).to_csv(Path(out_dir) / "eval_vq_diversite.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary)
    print(pd.DataFrame(div_rows))
    other = Path(out_dir) / "eval_metrics.csv"
    if other.exists():
        all_df = pd.concat([pd.read_csv(other), df], ignore_index=True)
        all_df.to_csv(Path(out_dir) / "eval_all_metrics.csv", index=False)
        all_sum = all_df.groupby(["method", "kind", "ratio"])[["psnr", "psnr_masked", "ssim", "lpips"]].mean().round(3)
        all_sum.to_csv(Path(out_dir) / "eval_all_summary.csv")
        print(all_sum)
    return vq, pc, device


def examples(vq, pc, device, split="test", out_dir="results", n=2, temperature=1.0,
             cases=(("irregular", 0.20), ("central", 0.40))):
    x_u8, names = load_split(split)
    titles = ["original", "masque", "telea"] + [f"VQ prop. {k + 1}" for k in range(4)]
    fig, axes = plt.subplots(n * len(cases), len(titles), figsize=(1.8 * len(titles), 1.8 * n * len(cases)))
    r = 0
    for i in range(n):
        img = x_u8[i].permute(1, 2, 0).numpy()
        for kind, ratio in cases:
            m = make_mask(kind, ratio, 128, mask_seed(names[i], kind, ratio))
            x = to_float(x_u8[i:i + 1]).to(device).repeat(4, 1, 1, 1)
            mt = torch.from_numpy(m).float()[None, None].to(device).repeat(4, 1, 1, 1)
            out = vq_inpaint(vq, pc, x, mt, temperature)
            panels = [img, apply_mask(img, m), inpaint(img, m, METHODS["telea"])] + \
                     [to_uint8(out[k]) for k in range(4)]
            for ax, t, im in zip(axes[r], titles, panels):
                ax.imshow(im)
                ax.set_title(f"{t} ({kind} {int(ratio * 100)}%)" if t == "masque" else t, fontsize=6)
                ax.axis("off")
            r += 1
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "eval_vq_exemples.png", dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--temperature", type=float, default=1.0)
    a = ap.parse_args()
    vq, pc, device = run(a.ckpt_dir, a.split, a.temperature)
    examples(vq, pc, device, a.split, temperature=a.temperature)
    print("Enregistre : results/eval_vq_*.csv et results/eval_vq_exemples.png")