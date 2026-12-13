"""Metriques d'evaluation. Images : HxWx3 uint8."""
import numpy as np
from skimage.metrics import structural_similarity


def psnr(a, b, mask=None):
    """PSNR en dB. Si mask est fourni, calcule seulement sur la zone masquee."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if mask is not None:
        m = mask.astype(bool)
        diff = a[m] - b[m]
    else:
        diff = a - b
    mse = np.mean(diff ** 2)
    if mse == 0:
        return float("inf")
    return 10 * np.log10(255.0 ** 2 / mse)


def ssim(a, b):
    return structural_similarity(a, b, channel_axis=2, data_range=255)


_lpips_model = None


def lpips_score(a, b):
    """Optionnel : necessite torch + lpips (a utiliser sur Colab)."""
    global _lpips_model
    import torch
    import lpips

    if _lpips_model is None:
        _lpips_model = lpips.LPIPS(net="alex")

    def to_tensor(x):
        return torch.from_numpy(x).permute(2, 0, 1).float().unsqueeze(0) / 127.5 - 1

    with torch.no_grad():
        return float(_lpips_model(to_tensor(a), to_tensor(b)))
    