"""Anomali ısı haritası yardımcıları: anomali haritasını normalize eder ve orijinal görüntünün üzerine çizer.

Yalnızca NumPy / Pillow / Matplotlib kullanır; bu sayede PyTorch ya da anomalib olmadan test edilebilir.
"""

from pathlib import Path
from typing import Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")  # pencere gerekmiyor; yalnızca dosya kaydediyoruz
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402


def to_numpy(x) -> Optional[np.ndarray]:
    """Torch tensörü, liste ya da dizi -> NumPy dizisi (None, None olarak kalır)."""
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def normalize_map(amap, vmin: Optional[float] = None, vmax: Optional[float] = None) -> np.ndarray:
    """Anomali haritasını [0, 1] aralığına ölçekler.

    Bir test setinin tüm görüntüleri için aynı vmin/vmax değerlerini verin; böylece renkler görüntüler
    arasında karşılaştırılabilir olur (soluk bir harita gerçekten "daha az anormal" anlamına gelir).
    """
    arr = np.squeeze(to_numpy(amap)).astype(np.float32)
    if arr.ndim != 2:
        raise ValueError(f"2 boyutlu bir anomali haritası bekleniyordu, gelen şekil: {arr.shape}")
    lo = float(arr.min()) if vmin is None else float(vmin)
    hi = float(arr.max()) if vmax is None else float(vmax)
    if hi - lo < 1e-12:
        return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def resize_map(amap01: np.ndarray, size_wh: Tuple[int, int]) -> np.ndarray:
    """[0, 1] aralığındaki bir haritayı bilineer enterpolasyonla (genişlik, yükseklik) boyutuna getirir."""
    img = Image.fromarray(amap01.astype(np.float32), mode="F")
    return np.asarray(img.resize(size_wh, Image.BILINEAR), dtype=np.float32).clip(0.0, 1.0)


def overlay(image_rgb: np.ndarray, amap01: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """'jet' renkli ısı haritasını aynı yükseklik/genişlikteki RGB uint8 görüntünün üzerine karıştırır."""
    if image_rgb.shape[:2] != amap01.shape:
        raise ValueError("Görüntü ile anomali haritasının yüksekliği ve genişliği aynı olmalı")
    heat = (plt.get_cmap("jet")(amap01)[..., :3] * 255).astype(np.float32)
    blended = (1 - alpha) * image_rgb.astype(np.float32) + alpha * heat
    return blended.clip(0, 255).astype(np.uint8)


def save_panel(image_path: str, amap, score: float, out_path: Path,
               vmin: float, vmax: float, gt_mask=None,
               titles: Sequence[str] = ("Orijinal", "Anomali ısı haritası", "Gerçek kusur maskesi")) -> Path:
    """Orijinal | ısı haritası bindirmesi | gerçek kusur maskesi (verildiyse) panellerini yan yana kaydeder."""
    image = np.asarray(Image.open(image_path).convert("RGB"))
    h, w = image.shape[:2]
    amap01 = resize_map(normalize_map(amap, vmin, vmax), (w, h))

    panels = [image, overlay(image, amap01)]
    mask = to_numpy(gt_mask)
    if mask is not None and np.squeeze(mask).ndim == 2:
        mask01 = resize_map(np.squeeze(mask).astype(np.float32), (w, h))
        panels.append((np.stack([mask01] * 3, axis=-1) * 255).astype(np.uint8))

    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.3))
    for ax, panel, title in zip(np.atleast_1d(axes), panels, titles):
        ax.imshow(panel)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.suptitle(f"{Path(image_path).parent.name}/{Path(image_path).name}   skor = {score:.3f}", fontsize=12)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path
