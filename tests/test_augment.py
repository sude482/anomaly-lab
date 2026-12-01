"""Eğitim artırması (anomaly_lab.augment) için testler; anomalib ya da veri seti gerekmez."""

from dataclasses import dataclass

import torch

from anomaly_lab.augment import AugmentedCopies, harmless_change, rotate_shift_reflect
from anomaly_lab.train_image import run_name


@dataclass
class Item:
    image: torch.Tensor

    def update(self, **kw):
        return Item(**{**self.__dict__, **kw})


class Base(torch.utils.data.Dataset):
    def __init__(self, n=3):
        self.images = [torch.rand(3, 40, 60, generator=torch.Generator().manual_seed(i)) for i in range(n)]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return Item(self.images[i])


def test_rotate_shift_keeps_size_and_has_no_flat_corners():
    img = torch.rand(3, 40, 60)
    out = rotate_shift_reflect(img, 10.0, 3, -2)
    assert out.shape == img.shape
    assert out[:, :4, :4].std() > 0.05            # köşe düz bir dolgu değil, görüntü dokusu


def test_shift_moves_content():
    img = torch.arange(60.0).repeat(3, 40, 1) / 60
    out = rotate_shift_reflect(img, 0.0, 5, 0)    # 5 piksel sağa
    assert torch.allclose(out[:, :, 10], img[:, :, 5])


def test_harmless_change_stays_in_range_and_is_seeded():
    img = torch.rand(3, 40, 60)
    a = harmless_change(img, torch.Generator().manual_seed(7))
    b = harmless_change(img, torch.Generator().manual_seed(7))
    assert a.shape == img.shape and a.min() >= 0 and a.max() <= 1
    assert torch.equal(a, b)


def test_augmented_copies_first_copy_is_original_rest_change():
    base = Base()
    ds = AugmentedCopies(base, copies=4, seed=1)
    assert len(ds) == 12
    for i in range(3):
        assert torch.equal(ds[i].image, base.images[i])
    changed = sum(not torch.equal(ds[i].image, base.images[i % 3]) for i in range(3, 12))
    assert changed >= 7                            # neredeyse hepsi değişmeli
    assert torch.equal(ds[5].image, AugmentedCopies(base, 4, seed=1)[5].image)   # tekrarlanabilir


def test_run_name_marks_augmentation():
    assert run_name("patchcore", "resnet18", 0.01, "synthetic", 0.2, 4) == \
        "patchcore_resnet18_coreset0.01_valsynth0.2_aug4"
    assert run_name("padim", "resnet18", 0.01, "synthetic", 0.2, 1) == "padim_resnet18_valsynth0.2"
