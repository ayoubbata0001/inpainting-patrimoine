"""Preparation du dataset : dedoublonnage, recadrage, redimensionnement, split 70/15/15."""
import argparse
import hashlib
import random
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def center_crop_resize(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return img.crop((left, top, left + s, top + s)).resize((size, size), Image.BICUBIC)


def prepare(raw_dir, out_dir, manifest_path, size=128, max_images=1500,
            seed=42, ratios=(0.70, 0.15, 0.15)):
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    files = sorted(
        p for p in raw_dir.rglob("*")
        if p.suffix.lower() in EXTS and not p.name.startswith("._")
    )
    print(f"{len(files)} images trouvees")
    if not files:
        raise SystemExit(f"Aucune image trouvee dans {raw_dir}. Verifie le telechargement.")

    seen, kept = set(), []
    for p in files:
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if h not in seen:
            seen.add(h)
            kept.append(p)
    print(f"{len(files) - len(kept)} doublons exacts supprimes")

    rng = random.Random(seed)
    rng.shuffle(kept)
    kept = kept[:max_images]

    n = len(kept)
    n_tr, n_va = int(ratios[0] * n), int(ratios[1] * n)
    splits = {"train": kept[:n_tr], "val": kept[n_tr:n_tr + n_va], "test": kept[n_tr + n_va:]}

    rows = []
    for split, items in splits.items():
        (out_dir / split).mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(tqdm(items, desc=split)):
            try:
                img = Image.open(p).convert("RGB")
            except Exception as e:
                print(f"Ignore {p.name}: {e}")
                continue
            name = f"{split}_{i:04d}.png"
            center_crop_resize(img, size).save(out_dir / split / name)
            rows.append({"file": name, "split": split,
                         "source": str(p.relative_to(raw_dir)),
                         "orig_w": img.width, "orig_h": img.height})

    df = pd.DataFrame(rows)
    Path(manifest_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(manifest_path, index=False)
    print(df.groupby("split").size())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--size", type=int, default=128, choices=[128, 256])
    ap.add_argument("--max-images", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    prepare(a.raw, a.out, a.manifest, a.size, a.max_images, a.seed)