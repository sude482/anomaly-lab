"""Eğitim için zararsız veri artırma: modele "ayna, küçük dönme, ışık ve konum değişimi kusur değildir" öğretir.

PatchCore ve PaDiM gradyanla öğrenmez; eğitim verisinden öznitelik toplar ve ilk epoch'un sonunda hafızayı
sabitler. Bu yüzden epoch sayısını artırmak işe yaramaz. Bunun yerine eğitim setini `copies` kez gezeriz:
0. kopya orijinal görüntülerdir, diğer kopyalarda her görüntüye rastgele (ama seed'e bağlı, tekrarlanabilir)
zararsız değişiklikler uygulanır. Böylece hafızada hem orijinal hem de değişmiş sağlam görünümler bulunur.

Değişiklikler ezber testi C'dekilerle aynı türdendir (memorization.py): yatay ayna, ±10 derece döndürme,
±%20 parlaklık, ±%5 kaydırma ve hafif gürültü. Döndürme ve kaydırmada köşeler yansıtmayla doldurulur;
düz renkli köşeler, modele gerçekte olmayan bir "normal" öğretirdi.
"""

from typing import Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms.v2 import functional as TF

# Her değişikliğin uygulanma olasılığı ve büyüklüğü
P_FLIP, P_ROTATE, P_BRIGHTNESS, P_SHIFT, P_NOISE = 0.5, 0.5, 0.5, 0.5, 0.3
MAX_DEGREES, MAX_BRIGHTNESS, MAX_SHIFT, MAX_NOISE_SIGMA = 10.0, 0.2, 0.05, 8 / 255


def _rand(g: torch.Generator, low: float = 0.0, high: float = 1.0) -> float:
    return float(low + (high - low) * torch.rand(1, generator=g))


def rotate_shift_reflect(image: torch.Tensor, degrees: float, dx: int, dy: int) -> torch.Tensor:
    """(C, H, W) görüntüyü döndürür ve kaydırır; boşalan kenarlar yansıtmayla doldurulur, boyut aynı kalır."""
    _, h, w = image.shape
    pad = int(0.25 * max(h, w)) + max(abs(dx), abs(dy))
    big = F.pad(image.unsqueeze(0), (pad, pad, pad, pad), mode="reflect").squeeze(0)
    if degrees:
        big = TF.rotate(big, degrees, interpolation=TF.InterpolationMode.BILINEAR)
    top, left = pad - dy, pad - dx      # pozitif dx/dy içeriği sağa/aşağı kaydırır
    return big[:, top:top + h, left:left + w]


def harmless_change(image: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """[0, 1] aralığındaki bir (C, H, W) görüntüye rastgele zararsız değişiklikler uygular."""
    out = image
    if _rand(g) < P_FLIP:
        out = out.flip(-1)
    degrees = _rand(g, -MAX_DEGREES, MAX_DEGREES) if _rand(g) < P_ROTATE else 0.0
    dx = dy = 0
    if _rand(g) < P_SHIFT:
        _, h, w = out.shape
        dx = round(_rand(g, -MAX_SHIFT, MAX_SHIFT) * w)
        dy = round(_rand(g, -MAX_SHIFT, MAX_SHIFT) * h)
    if degrees or dx or dy:
        out = rotate_shift_reflect(out, degrees, dx, dy)
    if _rand(g) < P_BRIGHTNESS:
        out = out * _rand(g, 1 - MAX_BRIGHTNESS, 1 + MAX_BRIGHTNESS)
    if _rand(g) < P_NOISE:
        out = out + torch.randn(out.shape, generator=g) * _rand(g, 0.0, MAX_NOISE_SIGMA)
    return out.clamp(0.0, 1.0)


class AugmentedCopies(Dataset):
    """Bir veri setini `copies` kez sunar: 0. kopya orijinal, diğerleri zararsız değişikliklerle.

    i. öğenin değişikliği yalnızca (seed, i) ile belirlenir: aynı seed aynı eğitim verisini verir,
    num_workers ne olursa olsun.
    """

    def __init__(self, base: Dataset, copies: int, seed: int = 0):
        if copies < 1:
            raise ValueError("copies en az 1 olmalı")
        self.base, self.copies, self.seed = base, copies, seed

    def __len__(self) -> int:
        return len(self.base) * self.copies

    def __getitem__(self, index: int):
        n = len(self.base)
        item = self.base[index % n]
        if index < n:
            return item                                  # 0. kopya: orijinal görüntü
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + index)
        image = harmless_change(item.image.as_subclass(torch.Tensor), g)
        return item.update(image=tv_tensors.Image(image))


def augmented_datamodule_class(base_cls):
    """`base_cls` (örn. MVTecAD) gibi davranan, ama eğitim dataloader'ı artırılmış kopyalar veren bir sınıf."""
    from torch.utils.data import DataLoader

    class Augmented(base_cls):
        def __init__(self, *args, copies: int = 1, augment_seed: int = 0, **kwargs):
            super().__init__(*args, **kwargs)
            self.copies, self.augment_seed = copies, augment_seed

        def train_dataloader(self):
            return DataLoader(
                AugmentedCopies(self.train_data, self.copies, self.augment_seed),
                shuffle=True,
                batch_size=self.train_batch_size,
                num_workers=self.num_workers,
                collate_fn=self.external_collate_fn or self.train_data.collate_fn,
            )

    Augmented.__name__ = f"Augmented{base_cls.__name__}"
    return Augmented


__all__: Sequence[str] = ["harmless_change", "rotate_shift_reflect", "AugmentedCopies", "augmented_datamodule_class"]
