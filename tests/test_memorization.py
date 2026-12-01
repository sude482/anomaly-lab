"""Ezber testlerinin yalnızca NumPy kullanan kısımları için testler."""

import numpy as np
import pytest
from PIL import Image

from anomaly_lab.memorization import (PERTURBATIONS, best_threshold, cross_fitted_f1, f1_at,
                                      separability_auroc)


def test_f1_and_best_threshold():
    s, y = np.array([0.1, 0.2, 0.6, 0.9]), np.array([0, 0, 1, 1])
    assert f1_at(s, y, 0.5) == 1.0
    assert f1_at(s, y, -np.inf) == pytest.approx(2 / 3)          # her şey işaretlendi
    assert 0.2 < best_threshold(s, y) <= 0.6


def test_separability_auroc():
    assert separability_auroc([0.1, 0.2], [0.8, 0.9]) == 1.0
    assert separability_auroc([0.5, 0.5], [0.5, 0.5]) == 0.5


def test_cross_fitted_f1_is_not_above_in_sample_on_noisy_scores():
    rng = np.random.default_rng(1)
    y = np.array([0] * 30 + [1] * 30)
    s = rng.normal(0, 1, 60) + 0.8 * y                            # sınıflar örtüşüyor
    r = cross_fitted_f1(s, y, repeats=50)
    assert r["cross_fitted_f1_mean"] <= r["in_sample_best_f1"]


def test_perturbations_keep_size_and_mode():
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (40, 50, 3), dtype=np.uint8))
    for name, fn in PERTURBATIONS.items():
        out = fn(img)
        assert out.size == img.size and out.mode == "RGB", name


def test_rotate_and_shift_leave_no_flat_border():
    from anomaly_lab.memorization import _rotate, _shift
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
    for out in (_rotate(img), _shift(img)):
        corner = np.asarray(out)[:6, :6].astype(float)
        assert corner.std() > 10            # tek bir dolgu rengi değil, hâlâ görüntü dokusu
    assert np.array_equal(np.asarray(_shift(img, frac=0.0)), np.asarray(img))


def test_cross_fitted_f1_reports_f1_at_given_threshold():
    s, y = np.array([0.1, 0.45, 0.6, 0.9]), np.array([0, 0, 1, 1])
    r = cross_fitted_f1(s, y, repeats=5, threshold=0.4)
    assert r["in_sample_f1_at_0.5"] == 1.0
    assert r["f1_at_run_threshold"] == pytest.approx(0.8)       # 0.45 sağlam görüntü de alarm veriyor
