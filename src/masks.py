"""Generation de masques binaires (1 = zone manquante, 0 = zone connue)."""
import zlib
from pathlib import Path

import cv2
import numpy as np

KINDS = ("square", "irregular", "central")
RATIOS = (0.10, 0.20, 0.40)


def mask_seed(name: str, kind: str, ratio: float) -> int:
    """Seed deterministe : meme image + meme type + meme ratio -> meme masque."""
    return zlib.crc32(f"{name}-{kind}-{ratio}".encode())


def _square(size, ratio, rng, centered):
    side = int(round(np.sqrt(ratio) * size))
    if centered:
        y = x = (size - side) // 2
    else:
        y = int(rng.integers(0, size - side + 1))
        x = int(rng.integers(0, size - side + 1))
    m = np.zeros((size, size), np.uint8)
    m[y:y + side, x:x + side] = 1
    return m


def _irregular(size, ratio, rng):
    m = np.zeros((size, size), np.uint8)
    target = ratio * size * size
    brush = max(3, size // 16)
    while m.sum() < target:
        x, y = int(rng.integers(0, size)), int(rng.integers(0, size))
        for _ in range(int(rng.integers(3, 8))):
            ang = rng.uniform(0, 2 * np.pi)
            length = int(rng.integers(size // 8, size // 3))
            nx = int(np.clip(x + length * np.cos(ang), 0, size - 1))
            ny = int(np.clip(y + length * np.sin(ang), 0, size - 1))
            width = int(rng.integers(brush // 2 + 1, brush + 1))
            cv2.line(m, (x, y), (nx, ny), 1, thickness=width)
            x, y = nx, ny
            if m.sum() >= target:
                break
    return m


def make_mask(kind: str, ratio: float, size: int = 128, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "square":
        return _square(size, ratio, rng, centered=False)
    if kind == "central":
        return _square(size, ratio, rng, centered=True)
    if kind == "irregular":
        return _irregular(size, ratio, rng)
    raise ValueError(f"type de masque inconnu : {kind}")


def apply_mask(img: np.ndarray, mask: np.ndarray, fill: int = 127) -> np.ndarray:
    """img : HxWx3 uint8. Remplit la zone manquante avec une valeur grise."""
    out = img.copy()
    out[mask.astype(bool)] = fill
    return out


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    # 1) verification des surfaces reelles
    print("type       ratio  moyenne  erreur_max")
    for kind in KINDS:
        for r in RATIOS:
            areas = [make_mask(kind, r, 128, seed=s).mean() for s in range(50)]
            print(f"{kind:10s} {r:.2f}   {np.mean(areas):.3f}    {np.max(np.abs(np.array(areas) - r)):.3f}")

    # 2) exemples visuels sur une image de test
    path = sorted(Path("data/processed/test").glob("*.png"))[0]
    img = np.array(Image.open(path).convert("RGB"))
    fig, axes = plt.subplots(3, 3, figsize=(7, 7))
    for i, kind in enumerate(KINDS):
        for j, r in enumerate(RATIOS):
            m = make_mask(kind, r, 128, mask_seed(path.name, kind, r))
            axes[i, j].imshow(apply_mask(img, m))
            axes[i, j].set_title(f"{kind} {int(r*100)}% (reel {m.mean()*100:.1f}%)", fontsize=8)
            axes[i, j].axis("off")
    fig.tight_layout()
    Path("results").mkdir(exist_ok=True)
    fig.savefig("results/masques_exemples.png", dpi=130)
    print("Enregistre : results/masques_exemples.png")