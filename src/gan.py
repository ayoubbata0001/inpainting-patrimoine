"""GAN d'inpainting : generateur U-Net + discriminateur PatchGAN (norm. spectrale, perte hinge)."""
import argparse
import csv
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.inpaint_data import InpaintDataset
from src.metrics import psnr


def down(i, o, norm=True):
    layers = [nn.Conv2d(i, o, 4, 2, 1, bias=not norm)]
    if norm:
        layers.append(nn.BatchNorm2d(o))
    layers.append(nn.LeakyReLU(0.2, True))
    return nn.Sequential(*layers)


def up(i, o):
    return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1, bias=False),
                         nn.BatchNorm2d(o), nn.ReLU(True))


class Generator(nn.Module):
    def __init__(self, base=64):
        super().__init__()
        self.d1 = down(4, base, norm=False)   # 64x64
        self.d2 = down(base, base * 2)        # 32
        self.d3 = down(base * 2, base * 4)    # 16
        self.d4 = down(base * 4, base * 8)    # 8
        self.d5 = down(base * 8, base * 8)    # 4
        self.u1 = up(base * 8, base * 8)      # 8
        self.u2 = up(base * 16, base * 4)     # 16
        self.u3 = up(base * 8, base * 2)      # 32
        self.u4 = up(base * 4, base)          # 64
        self.out = nn.Sequential(nn.ConvTranspose2d(base * 2, 3, 4, 2, 1), nn.Tanh())  # 128

    def forward(self, x, mask):
        h = torch.cat([x * (1 - mask), mask], 1)
        d1 = self.d1(h)
        d2 = self.d2(d1)
        d3 = self.d3(d2)
        d4 = self.d4(d3)
        d5 = self.d5(d4)
        u = self.u1(d5)
        u = self.u2(torch.cat([u, d4], 1))
        u = self.u3(torch.cat([u, d3], 1))
        u = self.u4(torch.cat([u, d2], 1))
        return self.out(torch.cat([u, d1], 1))


class Discriminator(nn.Module):
    def __init__(self, base=64):
        super().__init__()
        sn = nn.utils.spectral_norm

        def blk(i, o, stride=2):
            return nn.Sequential(sn(nn.Conv2d(i, o, 4, stride, 1)), nn.LeakyReLU(0.2, True))

        self.net = nn.Sequential(
            blk(4, base), blk(base, base * 2), blk(base * 2, base * 4),
            blk(base * 4, base * 8, stride=1), sn(nn.Conv2d(base * 8, 1, 4, 1, 1)))

    def forward(self, x, mask):
        return self.net(torch.cat([x, mask], 1))


def composite(pred, x, mask):
    """Garde les pixels connus a l'identique, ne remplace que le trou."""
    return pred * mask + x * (1 - mask)


def to_uint8(t):
    return ((t.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def validate(G, device, cases=(("irregular", 0.20), ("central", 0.20))):
    G.eval()
    out = {}
    for kind, ratio in cases:
        dl = DataLoader(InpaintDataset("val", train=False, fixed=(kind, ratio)),
                        batch_size=64, shuffle=False, num_workers=2)
        vals = []
        for x, m, _ in dl:
            x, m = x.to(device), m.to(device)
            comp = composite(G(x, m), x, m)
            for i in range(x.size(0)):
                vals.append(psnr(to_uint8(x[i]), to_uint8(comp[i]), m[i, 0].cpu().numpy()))
        out[f"psnr_masked_{kind}{int(ratio * 100)}"] = float(np.mean(vals))
    G.train()
    return out


@torch.no_grad()
def save_samples(G, device, path, n=6):
    G.eval()
    ds = InpaintDataset("val", train=False, fixed=("irregular", 0.20))
    fig, axes = plt.subplots(n, 3, figsize=(5, 1.7 * n))
    for r in range(n):
        x, m, _ = ds[r]
        x, m = x.unsqueeze(0).to(device), m.unsqueeze(0).to(device)
        comp = composite(G(x, m), x, m)[0]
        for ax, (title, im) in zip(axes[r], [("masque", x[0] * (1 - m[0])),
                                             ("GAN", comp), ("original", x[0])]):
            ax.imshow(to_uint8(im))
            ax.set_title(title, fontsize=7)
            ax.axis("off")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    G.train()


def train(cfg, ckpt_dir, epochs=None):
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    epochs = epochs or cfg["epochs"]

    G, D = Generator(cfg["base"]).to(device), Discriminator(cfg["base"]).to(device)
    optG = torch.optim.Adam(G.parameters(), lr=cfg["lr_g"], betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=cfg["lr_d"], betas=(0.5, 0.999))
    dl = DataLoader(InpaintDataset("train", train=True), batch_size=cfg["batch_size"],
                    shuffle=True, num_workers=2, drop_last=True)

    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    start, best = 0, -1.0
    last = ckpt_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device)
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"])
        optG.load_state_dict(ck["optG"]); optD.load_state_dict(ck["optD"])
        start, best = ck["epoch"], ck["best"]
        print(f"Reprise a l'epoch {start} (meilleur PSNR masque val : {best:.2f})")

    log_path = ckpt_dir / "train_log.csv"
    for epoch in range(start, epochs):
        t0 = time.time()
        sums = {"d": 0.0, "g": 0.0, "rec": 0.0}
        for x, m, _ in dl:
            x, m = x.to(device), m.to(device)
            fake = G(x, m)
            comp = composite(fake, x, m)

            d_loss = F.relu(1 - D(x, m)).mean() + F.relu(1 + D(comp.detach(), m)).mean()
            optD.zero_grad(); d_loss.backward(); optD.step()

            l1 = (fake - x).abs()
            hole = (l1 * m).sum() / (m.sum() * 3 + 1e-8)
            valid = (l1 * (1 - m)).sum() / ((1 - m).sum() * 3 + 1e-8)
            rec = cfg["w_hole"] * hole + cfg["w_valid"] * valid
            g_loss = rec + cfg["w_adv"] * (-D(comp, m).mean())
            optG.zero_grad(); g_loss.backward(); optG.step()

            sums["d"] += d_loss.item(); sums["g"] += g_loss.item(); sums["rec"] += rec.item()

        n = len(dl)
        row = {"epoch": epoch + 1, "d_loss": sums["d"] / n, "g_loss": sums["g"] / n,
               "rec": sums["rec"] / n, "sec": round(time.time() - t0, 1)}

        if (epoch + 1) % cfg["val_every"] == 0 or epoch + 1 == epochs:
            row.update(validate(G, device))
            score = np.mean([v for k, v in row.items() if k.startswith("psnr_masked")])
            if score > best:
                best = float(score)
                torch.save({"G": G.state_dict(), "cfg": cfg, "epoch": epoch + 1}, ckpt_dir / "best.pt")
            torch.save({"G": G.state_dict(), "D": D.state_dict(), "optG": optG.state_dict(),
                        "optD": optD.state_dict(), "epoch": epoch + 1, "best": best}, last)
            save_samples(G, device, ckpt_dir / "samples" / f"epoch_{epoch + 1:03d}.png")

        new = not log_path.exists()
        with open(log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new:
                w.writeheader()
            w.writerow(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/gan.yaml")
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    train(cfg, a.ckpt_dir, a.epochs)