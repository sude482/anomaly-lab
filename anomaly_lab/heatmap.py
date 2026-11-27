"""Anomaly heatmap helpers: normalise an anomaly map and draw it over the original image.

Pure NumPy / Pillow / Matplotlib, so it can be tested without PyTorch or anomalib.
"""

from pathlib import Path
from typing import Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")  # no window needed; we only save files
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402


def to_numpy(x) -> Optional[np.ndarray]:
    """Torch tensor, list or array -> NumPy array (None stays None)."""
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def normalize_map(amap, vmin: Optional[float] = None, vmax: Optional[float] = None) -> np.ndarray:
    """Scales an anomaly map to [0, 1].

    Pass the same vmin/vmax for every image of a test set, so colours are comparable
    between images (a pale map then really means "less anomalous").
    """
    arr = np.squeeze(to_numpy(amap)).astype(np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D anomaly map, got shape {arr.shape}")
    lo = float(arr.min()) if vmin is None else float(vmin)
    hi = float(arr.max()) if vmax is None else float(vmax)
    if hi - lo < 1e-12:
        return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def resize_map(amap01: np.ndarray, size_wh: Tuple[int, int]) -> np.ndarray:
    """Resizes a [0, 1] map to (width, height) with bilinear interpolation."""
    img = Image.fromarray(amap01.astype(np.float32), mode="F")
    return np.asarray(img.resize(size_wh, Image.BILINEAR), dtype=np.float32).clip(0.0, 1.0)


def overlay(image_rgb: np.ndarray, amap01: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blends a 'jet' coloured heatmap over an RGB uint8 image of the same height/width."""
    if image_rgb.shape[:2] != amap01.shape:
        raise ValueError("Image and anomaly map must have the same height and width")
    heat = (plt.get_cmap("jet")(amap01)[..., :3] * 255).astype(np.float32)
    blended = (1 - alpha) * image_rgb.astype(np.float32) + alpha * heat
    return blended.clip(0, 255).astype(np.uint8)


def save_panel(image_path: str, amap, score: float, out_path: Path,
               vmin: float, vmax: float, gt_mask=None,
               titles: Sequence[str] = ("Original", "Anomaly heatmap", "Ground truth")) -> Path:
    """Saves original | heatmap overlay | ground-truth mask (if given) side by side."""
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
    fig.suptitle(f"{Path(image_path).parent.name}/{Path(image_path).name}   score = {score:.3f}", fontsize=12)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path
