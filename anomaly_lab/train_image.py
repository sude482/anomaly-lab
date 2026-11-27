"""Week 1: unsupervised image anomaly detection on one MVTec AD category.

The model sees only defect-free ("good") training images. At test time it scores every
image and produces a pixel-level anomaly map, which we save as heatmaps.

Run from the project root:
    python -m anomaly_lab.train_image --category bottle --model patchcore
"""

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np

from anomaly_lab.heatmap import save_panel, to_numpy

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train and evaluate an image anomaly model on MVTec AD")
    p.add_argument("--category", default="bottle",
                   help="MVTec AD category, e.g. bottle, hazelnut, screw, carpet")
    p.add_argument("--model", choices=["patchcore", "padim"], default="patchcore")
    p.add_argument("--backbone", default="resnet18",
                   help="Pretrained feature extractor (resnet18 is fast on CPU; wide_resnet50_2 is stronger)")
    p.add_argument("--coreset", type=float, default=0.1,
                   help="PatchCore memory bank sampling ratio (smaller = faster, less memory)")
    p.add_argument("--data-root", default=str(PROJECT_ROOT / "datasets" / "MVTecAD"))
    p.add_argument("--out", default=str(PROJECT_ROOT / "outputs"))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=0, help="0 is the safe choice on Windows")
    p.add_argument("--heatmaps-per-type", type=int, default=4,
                   help="How many heatmaps to save for each defect type (and for 'good')")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def build_model(name: str, backbone: str, coreset: float):
    from anomalib.models import Padim, Patchcore

    if name == "patchcore":
        return Patchcore(backbone=backbone, layers=["layer2", "layer3"], coreset_sampling_ratio=coreset)
    return Padim(backbone=backbone, layers=["layer1", "layer2", "layer3"])


def field(batch: Any, name: str):
    """Reads a field from an anomalib batch object (v2) or a dict (older versions)."""
    if isinstance(batch, dict):
        return batch.get(name)
    return getattr(batch, name, None)


def collect_rows(batches: Iterable[Any]) -> List[Dict[str, Any]]:
    """Flattens prediction batches into one row per image."""
    rows = []
    for batch in batches:
        paths = field(batch, "image_path")
        scores = to_numpy(field(batch, "pred_score"))
        maps = field(batch, "anomaly_map")
        gt_labels = to_numpy(field(batch, "gt_label"))
        pred_labels = to_numpy(field(batch, "pred_label"))
        gt_masks = field(batch, "gt_mask")
        for i, path in enumerate(paths):
            rows.append({
                "image_path": str(path),
                "defect_type": Path(path).parent.name,          # folder name: good, broken_large, ...
                "score": float(np.ravel(scores)[i]),
                "gt_label": int(np.ravel(gt_labels)[i]) if gt_labels is not None else None,
                "pred_label": int(np.ravel(pred_labels)[i]) if pred_labels is not None else None,
                "anomaly_map": to_numpy(maps[i]) if maps is not None else None,
                "gt_mask": to_numpy(gt_masks[i]) if gt_masks is not None else None,
            })
    return rows


def image_auroc(rows: List[Dict[str, Any]]) -> float:
    """Our own image-level AUROC, as a cross-check of the library's number."""
    from sklearn.metrics import roc_auc_score

    labels = [r["gt_label"] for r in rows]
    if None in labels or len(set(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, [r["score"] for r in rows]))


def save_heatmaps(rows: List[Dict[str, Any]], out_dir: Path, per_type: int) -> int:
    """Saves the highest-scoring examples of each defect type; one colour scale for all images."""
    maps = [r["anomaly_map"] for r in rows if r["anomaly_map"] is not None]
    if not maps:
        return 0
    vmin = float(min(m.min() for m in maps))
    vmax = float(np.percentile(np.concatenate([m.ravel() for m in maps]), 99.5))
    by_type = defaultdict(list)
    for r in rows:
        if r["anomaly_map"] is not None:
            by_type[r["defect_type"]].append(r)
    saved = 0
    for defect_type, items in by_type.items():
        for r in sorted(items, key=lambda x: x["score"], reverse=True)[:per_type]:
            name = f"{defect_type}_{Path(r['image_path']).stem}.png"
            save_panel(r["image_path"], r["anomaly_map"], r["score"], out_dir / name, vmin, vmax, r["gt_mask"])
            saved += 1
    return saved


def to_jsonable(value):
    if hasattr(value, "item"):
        return value.item()
    return value


def main(argv=None) -> None:
    args = parse_args(argv)
    from anomalib.data import MVTecAD
    from anomalib.engine import Engine
    from lightning.pytorch import seed_everything

    seed_everything(args.seed, workers=True)
    run_name = f"{args.model}_{args.backbone}" + (f"_coreset{args.coreset}" if args.model == "patchcore" else "")
    run_dir = Path(args.out) / "image" / args.category / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    datamodule = MVTecAD(root=args.data_root, category=args.category,
                         train_batch_size=args.batch_size, eval_batch_size=args.batch_size,
                         num_workers=args.num_workers)   # downloads the category on first run
    model = build_model(args.model, args.backbone, args.coreset)
    engine = Engine(default_root_dir=str(run_dir / "anomalib"))

    t0 = time.perf_counter()
    engine.fit(model=model, datamodule=datamodule)
    fit_seconds = time.perf_counter() - t0

    test_metrics = engine.test(model=model, datamodule=datamodule)

    t0 = time.perf_counter()
    predictions = engine.predict(model=model, datamodule=datamodule)
    predict_seconds = time.perf_counter() - t0

    rows = collect_rows(predictions or [])
    n_heatmaps = save_heatmaps(rows, run_dir / "heatmaps", args.heatmaps_per_type)

    with open(run_dir / "scores.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image_path", "defect_type", "score", "gt_label", "pred_label"])
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    summary = {
        "category": args.category,
        "model": args.model,
        "backbone": args.backbone,
        "anomalib_metrics": {k: to_jsonable(v) for d in (test_metrics or []) for k, v in d.items()},
        "our_image_auroc": image_auroc(rows),
        "test_images": len(rows),
        "fit_seconds": round(fit_seconds, 1),
        "ms_per_test_image": round(1000 * predict_seconds / max(1, len(rows)), 1),
        "heatmaps_saved": n_heatmaps,
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nResults written to: {run_dir}")


if __name__ == "__main__":
    main()
