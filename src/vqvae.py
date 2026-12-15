"""VQ-VAE + PixelCNN pour l'inpainting.
Le VQ-VAE transforme l'image en grille de codes 32x32, le PixelCNN predit les codes manquants,
le decodeur reconstruit l'image."""
import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image


# ---------- donnees ----------
def load_split(split, root="data/processed"):
    files = sorted((Path(root) / split).glob("*.png"))
    if not files:
        raise FileNotFoundError(f"Aucune image dans {root}/{split}")
    arr = np.stack([np.array(Image.open(p).convert("RGB")) for p in files])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous(), [p.name for p in files]


def to_float(x_uint8):
    return x_uint8.float() / 127.5 - 1


def to_uint8(t):
    """t : 3xHxW dans [-1, 1] -> HxWx3 uint8."""
    return ((t.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()


# ---------- VQ-VAE ----------
class Res(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(nn.ReLU(True), nn.Conv2d(ch, ch // 2, 3, 1, 1),
                                 nn.ReLU(True), nn.Conv2d(ch // 2, ch, 1))

    def forward(self, x):
        return x + self.net(x)


class VectorQuantizerEMA(nn.Module):
    def __init__(self, K=512, D=64, decay=0.99, eps=1e-5):
        super().__init__()
        self.K, self.D, self.decay, self.eps = K, D, decay, eps
        embed = torch.randn(K, D)
        self.register_buffer("embed", embed)
        self.register_buffer("cluster_size", torch.zeros(K))
        self.register_buffer("embed_avg", embed.clone())

    def forward(self, z):
        B, D, H, W = z.shape
        zp = z.permute(0, 2, 3, 1).contiguous()
        flat = zp.view(-1, D)
        dist = (flat.pow(2).sum(1, keepdim=True) - 2 * flat @ self.embed.t()
                + self.embed.pow(2).sum(1)[None])
        idx = dist.argmin(1)
        onehot = F.one_hot(idx, self.K).type(flat.dtype)
        if self.training:
            with torch.no_grad():
                self.cluster_size.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
                self.embed_avg.mul_(self.decay).add_(onehot.t() @ flat, alpha=1 - self.decay)
                n = self.cluster_size.sum()
                cs = (self.cluster_size + self.eps) / (n + self.K * self.eps) * n
                self.embed.copy_(self.embed_avg / cs.unsqueeze(1))
        zq = F.embedding(idx, self.embed).view_as(zp)
        commit = F.mse_loss(zq.detach(), zp)
        zq = zp + (zq - zp).detach()
        avg = onehot.mean(0)
        perplexity = torch.exp(-(avg * torch.log(avg + 1e-10)).sum())
        return zq.permute(0, 3, 1, 2).contiguous(), commit, idx.view(B, H, W), perplexity

    @torch.no_grad()
    def reset_dead(self, z, thresh=0.03):
        """Reinitialise les codes jamais utilises avec des sorties de l'encodeur."""
        flat = z.permute(0, 2, 3, 1).reshape(-1, self.D)
        dead = self.cluster_size < thresh
        n = int(dead.sum())
        if n == 0:
            return 0
        pick = flat[torch.randint(0, flat.size(0), (n,), device=flat.device)]
        self.embed[dead] = pick
        self.embed_avg[dead] = pick
        self.cluster_size[dead] = 1.0
        return n


class VQVAE(nn.Module):
    def __init__(self, K=512, D=64, hidden=128, decay=0.99):
        super().__init__()
        h = hidden
        self.enc = nn.Sequential(
            nn.Conv2d(3, h, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(h, h, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(h, h, 3, 1, 1), Res(h), Res(h),
            nn.ReLU(True), nn.Conv2d(h, D, 1))
        self.vq = VectorQuantizerEMA(K, D, decay)
        self.dec = nn.Sequential(
            nn.Conv2d(D, h, 3, 1, 1), Res(h), Res(h), nn.ReLU(True),
            nn.ConvTranspose2d(h, h, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(h, 3, 4, 2, 1), nn.Tanh())

    def forward(self, x):
        z = self.enc(x)
        zq, commit, idx, perp = self.vq(z)
        return self.dec(zq), commit, idx, perp, z

    @torch.no_grad()
    def encode_indices(self, x):
        return self.vq(self.enc(x))[2]

    @torch.no_grad()
    def decode_indices(self, idx):
        zq = F.embedding(idx, self.vq.embed).permute(0, 3, 1, 2).contiguous()
        return self.dec(zq)


# ---------- PixelCNN ----------
class MaskedConv2d(nn.Conv2d):
    def __init__(self, mask_type, *args, **kw):
        super().__init__(*args, **kw)
        assert mask_type in ("A", "B")
        self.register_buffer("mask", torch.ones_like(self.weight))
        _, _, h, w = self.weight.shape
        yc, xc = h // 2, w // 2
        self.mask[:, :, yc, xc + (1 if mask_type == "B" else 0):] = 0
        self.mask[:, :, yc + 1:] = 0

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, self.bias, self.stride, self.padding)


class PCBlock(nn.Module):
    def __init__(self, ch, p=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.ReLU(True), nn.Conv2d(ch, ch // 2, 1),
            nn.ReLU(True), MaskedConv2d("B", ch // 2, ch // 2, 3, padding=1),
            nn.ReLU(True), nn.Conv2d(ch // 2, ch, 1), nn.Dropout2d(p))

    def forward(self, x):
        return x + self.net(x)


class PixelCNN(nn.Module):
    def __init__(self, K=512, ch=128, layers=8, p=0.0):
        super().__init__()
        self.emb = nn.Embedding(K, ch)
        self.inp = MaskedConv2d("A", ch, ch, 7, padding=3)
        self.blocks = nn.Sequential(*[PCBlock(ch, p) for _ in range(layers)])
        self.out = nn.Sequential(nn.ReLU(True), nn.Conv2d(ch, ch, 1), nn.ReLU(True), nn.Conv2d(ch, K, 1))

    def forward(self, idx):
        x = self.emb(idx).permute(0, 3, 1, 2)
        return self.out(self.blocks(self.inp(x)))


@torch.no_grad()
def sample_codes(pc, known_idx, unknown, temperature=1.0):
    """Remplit les codes inconnus un par un (ordre raster), en gardant les codes connus."""
    idx = known_idx.clone()
    _, H, W = idx.shape
    for i in range(H):
        for j in range(W):
            if not unknown[:, i, j].any():
                continue
            probs = F.softmax(pc(idx)[:, :, i, j] / temperature, dim=-1)
            s = torch.multinomial(probs, 1).squeeze(1)
            idx[:, i, j] = torch.where(unknown[:, i, j], s, idx[:, i, j])
    return idx


@torch.no_grad()
def vq_inpaint(vq, pc, x, mask, temperature=1.0, dilate=True):
    """x : Bx3x128x128 dans [-1,1] ; mask : Bx1x128x128 (1 = manquant). Retourne l'image completee."""
    codes = vq.encode_indices(x * (1 - mask))          # zone manquante = gris (0)
    unknown = F.max_pool2d(mask, 4) > 0                 # cellule 4x4 touchee par le masque
    if dilate:                                          # les codes voisins du trou sont contamines
        unknown = F.max_pool2d(unknown.float(), 3, 1, 1) > 0
    idx = sample_codes(pc, codes, unknown.squeeze(1), temperature)
    rec = vq.decode_indices(idx)
    return rec * mask + x * (1 - mask)


# ---------- chargement ----------
def load_vq(path, device):
    ck = torch.load(path, map_location=device)
    c = ck["cfg"]
    m = VQVAE(c["K"], c["D"], c["hidden"], c["decay"]).to(device)
    m.load_state_dict(ck["model"])
    return m.eval()


def load_pc(path, device):
    ck = torch.load(path, map_location=device)
    c = ck["cfg"]
    m = PixelCNN(c["K"], c["pc_channels"], c["pc_layers"], c.get("pc_dropout", 0.0)).to(device)
    m.load_state_dict(ck["model"])
    return m.eval()


# ---------- entrainement ----------
def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def log_row(path, fields, row):
    new = not Path(path).exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        if new:
            w.writeheader()
        w.writerow(row)


@torch.no_grad()
def val_psnr(model, xva, device, bs=128):
    model.eval()
    vals = []
    for b in range(0, len(xva), bs):
        x = to_float(xva[b:b + bs]).to(device)
        rec = model.dec(model.vq(model.enc(x))[0])
        mse = (((rec.clamp(-1, 1) - x) * 127.5) ** 2).mean(dim=(1, 2, 3))
        vals.append(10 * torch.log10(255.0 ** 2 / mse))
    model.train()
    return float(torch.cat(vals).mean())


def train_vq(cfg, ckpt_dir, epochs=None):
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    epochs = epochs or cfg["vq_epochs"]
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    xtr, _ = load_split("train")
    xva, _ = load_split("val")
    model = VQVAE(cfg["K"], cfg["D"], cfg["hidden"], cfg["decay"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["vq_lr"])
    start, best, step = 0, -1.0, 0
    last = ckpt_dir / "vq_last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start, best, step = ck["epoch"], ck["best"], ck["step"]
        print(f"Reprise VQ-VAE a l'epoch {start}")
    bs = cfg["vq_batch"]
    fields = ["epoch", "recon_mse", "perplexity", "sec", "val_psnr", "codes_reinit"]
    for epoch in range(start, epochs):
        t0 = time.time()
        perm = torch.randperm(len(xtr))
        mse_sum = perp_sum = 0.0
        reinit = 0
        nb = 0
        for b in range(0, len(xtr) - bs + 1, bs):
            x = to_float(xtr[perm[b:b + bs]]).to(device)
            flip = torch.rand(x.size(0), device=device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
            rec, commit, _, perp, z = model(x)
            mse = F.mse_loss(rec, x)
            loss = mse + cfg["beta"] * commit
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % 50 == 0:
                reinit += model.vq.reset_dead(z.detach())
            mse_sum += mse.item()
            perp_sum += perp.item()
            nb += 1
        row = {"epoch": epoch + 1, "recon_mse": round(mse_sum / nb, 5),
               "perplexity": round(perp_sum / nb, 1), "sec": round(time.time() - t0, 1),
               "codes_reinit": reinit}
        if (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            v = val_psnr(model, xva, device)
            row["val_psnr"] = round(v, 3)
            if v > best:
                best = v
                torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch + 1},
                           ckpt_dir / "vq_best.pt")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1,
                        "best": best, "step": step}, last)
        log_row(ckpt_dir / "vq_log.csv", fields, row)
        print(row)


@torch.no_grad()
def encode_all(vq, x_u8, device, tf=None, bs=128):
    """Encode toutes les images en grilles de codes ; tf = augmentation optionnelle."""
    out = []
    for b in range(0, len(x_u8), bs):
        x = to_float(x_u8[b:b + bs]).to(device)
        if tf is not None:
            x = tf(x)
        out.append(vq.encode_indices(x).cpu())
    return torch.cat(out)


def train_pc(cfg, ckpt_dir, epochs=None):
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    epochs = epochs or cfg["pc_epochs"]
    ckpt_dir = Path(ckpt_dir)
    vq = load_vq(ckpt_dir / "vq_best.pt", device)
    xtr, _ = load_split("train")
    xva, _ = load_split("val")
    # augmentation : original, flip horizontal, flip vertical, les deux (x4)
    tfs = [None, lambda x: x.flip(3), lambda x: x.flip(2), lambda x: x.flip(2).flip(3)]
    idx_tr = torch.cat([encode_all(vq, xtr, device, tf=t) for t in tfs])
    idx_va = encode_all(vq, xva, device)
    print(f"sequences train : {len(idx_tr)} | codes utilises (train) : "
          f"{idx_tr.unique().numel()}/{cfg['K']}")

    pc = PixelCNN(cfg["K"], cfg["pc_channels"], cfg["pc_layers"], cfg.get("pc_dropout", 0.0)).to(device)
    opt = torch.optim.AdamW(pc.parameters(), lr=cfg["pc_lr"], weight_decay=cfg.get("pc_wd", 0.0))
    start, best = 0, 1e9
    last = ckpt_dir / "pc_last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device)
        pc.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start, best = ck["epoch"], ck["best"]
        print(f"Reprise PixelCNN a l'epoch {start}")
    bs = cfg["pc_batch"]
    fields = ["epoch", "train_ce", "val_ce", "sec"]
    for epoch in range(start, epochs):
        t0 = time.time()
        pc.train()
        perm = torch.randperm(len(idx_tr))
        tot, nb = 0.0, 0
        for b in range(0, len(idx_tr) - bs + 1, bs):
            idx = idx_tr[perm[b:b + bs]].to(device)
            loss = F.cross_entropy(pc(idx), idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        pc.eval()
        with torch.no_grad():
            vals = [F.cross_entropy(pc(i.to(device)), i.to(device)).item()
                    for i in idx_va.split(bs)]
        v = float(np.mean(vals))
        if v < best:
            best = v
            torch.save({"model": pc.state_dict(), "cfg": cfg, "epoch": epoch + 1},
                       ckpt_dir / "pc_best.pt")
        torch.save({"model": pc.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1,
                    "best": best}, last)
        row = {"epoch": epoch + 1, "train_ce": round(tot / nb, 4), "val_ce": round(v, 4),
               "sec": round(time.time() - t0, 1)}
        log_row(ckpt_dir / "pc_log.csv", fields, row)
        print(row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["vq", "pixelcnn"])
    ap.add_argument("--config", default="configs/vqvae.yaml")
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    (train_vq if a.stage == "vq" else train_pc)(cfg, a.ckpt_dir, a.epochs)