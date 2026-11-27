"""Fast tests that need no GPU, PyTorch or anomalib."""

import numpy as np
import pytest
from PIL import Image

from anomaly_lab.heatmap import normalize_map, overlay, resize_map, save_panel
from anomaly_lab.train_image import collect_rows, image_auroc, save_heatmaps


def test_normalize_map_uses_given_scale_and_clips():
    amap = np.array([[0.0, 5.0], [10.0, 20.0]])
    out = normalize_map(amap, vmin=0.0, vmax=10.0)
    assert out.min() == 0.0 and out.max() == 1.0
    assert out[0, 1] == pytest.approx(0.5)


def test_normalize_map_flat_map_is_zero_and_squeezes_channel():
    out = normalize_map(np.ones((1, 4, 4)))
    assert out.shape == (4, 4) and not out.any()


def test_resize_and_overlay_keep_image_shape():
    image = np.zeros((30, 40, 3), dtype=np.uint8)
    amap = resize_map(np.random.rand(8, 8).astype(np.float32), (40, 30))
    assert amap.shape == (30, 40)
    out = overlay(image, amap)
    assert out.shape == image.shape and out.dtype == np.uint8


def test_overlay_rejects_size_mismatch():
    with pytest.raises(ValueError):
        overlay(np.zeros((10, 10, 3), np.uint8), np.zeros((5, 5), np.float32))


def _fake_dataset(tmp_path):
    paths = []
    for folder in ("good", "broken_large"):
        (tmp_path / folder).mkdir()
        for i in range(2):
            p = tmp_path / folder / f"00{i}.png"
            Image.fromarray(np.full((32, 32, 3), 120, np.uint8)).save(p)
            paths.append(str(p))
    return paths


def test_collect_rows_auroc_and_heatmaps_from_dict_batches(tmp_path):
    paths = _fake_dataset(tmp_path)
    batch = {   # older anomalib returned dicts; v2 returns objects with the same field names
        "image_path": paths,
        "pred_score": np.array([0.1, 0.2, 0.8, 0.9]),
        "gt_label": np.array([0, 0, 1, 1]),
        "pred_label": np.array([0, 0, 1, 1]),
        "anomaly_map": np.random.rand(4, 1, 8, 8).astype(np.float32),
        "gt_mask": np.zeros((4, 8, 8), np.float32),
    }
    rows = collect_rows([batch])
    assert [r["defect_type"] for r in rows] == ["good", "good", "broken_large", "broken_large"]
    assert image_auroc(rows) == pytest.approx(1.0)

    saved = save_heatmaps(rows, tmp_path / "out", per_type=1)
    assert saved == 2
    assert len(list((tmp_path / "out").glob("*.png"))) == 2


def test_save_panel_writes_file(tmp_path):
    paths = _fake_dataset(tmp_path)
    out = save_panel(paths[0], np.random.rand(8, 8), 0.5, tmp_path / "p.png", 0.0, 1.0)
    assert out.exists()
