"""Dataset PyTorch pour l'inpainting : images 128x128 + masques."""
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.masks import KINDS, make_mask, mask_seed


class InpaintDataset(Dataset):
    """train=True : masques aleatoires (type + ratio 5-45 %) et flip horizontal.
    train=False : masques deterministes, identiques a ceux de la baseline,
    pour un couple fixe fixed=(kind, ratio)."""

    def __init__(self, split, root="data/processed", train=True, fixed=None):
        self.files = sorted((Path(root) / split).glob("*.png"))
        if not self.files:
            raise FileNotFoundError(f"Aucune image dans {root}/{split}")
        if not train and fixed is None:
            raise ValueError("fixed=(kind, ratio) est obligatoire hors entrainement")
        self.train = train
        self.fixed = fixed

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        p = self.files[i]
        img = np.array(Image.open(p).convert("RGB"))
        size = img.shape[0]
        if self.train:
            if random.random() < 0.5:
                img = img[:, ::-1].copy()
            kind = random.choice(KINDS)
            ratio = random.uniform(0.05, 0.45)
            seed = random.randrange(2 ** 31)
        else:
            kind, ratio = self.fixed
            seed = mask_seed(p.name, kind, ratio)
        m = make_mask(kind, ratio, size, seed)
        x = torch.from_numpy(img).permute(2, 0, 1).float() / 127.5 - 1
        mask = torch.from_numpy(m).float().unsqueeze(0)
        return x, mask, p.name