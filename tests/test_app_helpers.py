"""Arayüzün sonuç okuyan yardımcı fonksiyonları için testler (gradio, torch ya da gerçek çalıştırma gerekmez)."""

import json

import numpy as np
import pytest
from PIL import Image

from anomaly_lab.app import (discover_runs, run_threshold, find_checkpoint, gt_mask_path, per_type_summary,
                             results_table, list_test_images)


def _fake_run(root, category, name, metrics, versions=()):
    run = root / category / name
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(json.dumps(metrics))
    for v in versions:
        ck = run / "anomalib" / "Patchcore" / "MVTecAD" / category / v / "weights" / "lightning" / "model.ckpt"
        ck.parent.mkdir(parents=True)
        ck.write_bytes(b"")
    return run


def test_discover_runs_and_results_table(tmp_path):
    _fake_run(tmp_path, "bottle", "patchcore_resnet18_coreset0.01",
              {"category": "bottle", "model": "patchcore", "backbone": "resnet18",
               "anomalib_metrics": {"image_AUROC": 0.99876}, "fit_seconds": 130.3})
    runs = discover_runs(tmp_path)
    assert list(runs) == ["bottle / patchcore_resnet18_coreset0.01"]
    row = results_table(runs)[0]
    assert row[:5] == ["bottle", "patchcore", "resnet18", "0.01", 0.999]   # coreset klasör adından okunuyor


def test_find_checkpoint_prefers_recorded_then_newest_version(tmp_path):
    m = {"category": "bottle", "model": "patchcore", "backbone": "resnet18"}
    run = _fake_run(tmp_path, "bottle", "old", m, versions=("v0", "v1", "v10"))
    assert find_checkpoint(run).parts[-4] == "v10"            # alfabetik değil, sayısal sıralama
    m["checkpoint"] = "anomalib/Patchcore/MVTecAD/bottle/v0/weights/lightning/model.ckpt"
    (run / "metrics.json").write_text(json.dumps(m))
    assert find_checkpoint(run).parts[-4] == "v0"
    assert find_checkpoint(_fake_run(tmp_path, "bottle", "empty", m)) is None


def test_per_type_summary_counts_correct_at_threshold():
    scores = [{"defect_type": "good", "score": 0.2, "gt_label": 0},
              {"defect_type": "good", "score": 0.7, "gt_label": 0},
              {"defect_type": "crack", "score": 0.9, "gt_label": 1}]
    assert per_type_summary(scores) == [["good", 2, pytest.approx(0.45), "1/2"], ["crack", 1, 0.9, "1/1"]]


def test_test_images_and_gt_mask_path(tmp_path):
    img = np.zeros((4, 4, 3), np.uint8)
    for t in ("good", "crack"):
        (tmp_path / "bottle" / "test" / t).mkdir(parents=True)
        Image.fromarray(img).save(tmp_path / "bottle" / "test" / t / "000.png")
    (tmp_path / "bottle" / "ground_truth" / "crack").mkdir(parents=True)
    Image.fromarray(img[..., 0]).save(tmp_path / "bottle" / "ground_truth" / "crack" / "000_mask.png")

    images = list_test_images("bottle", tmp_path)
    assert sorted(images) == ["crack/000.png", "good/000.png"]
    assert gt_mask_path(images["crack/000.png"]).name == "000_mask.png"
    assert gt_mask_path(images["good/000.png"]) is None


def test_run_threshold_prefers_calibrated_file(tmp_path):
    m = {"category": "screw", "model": "patchcore", "backbone": "resnet18", "val_split": "synthetic"}
    run = _fake_run(tmp_path, "screw", "r", m)
    assert run_threshold(run) == (0.5, "anomalib, synthetic doğrulama")
    (run / "threshold.json").write_text(json.dumps({"threshold": 0.455, "rule": "at most 5%"}))
    assert run_threshold(run) == (0.455, "at most 5%")
