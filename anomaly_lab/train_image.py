"""1. hafta: tek bir MVTec AD kategorisinde gözetimsiz görüntü anomali tespiti.

Model yalnızca kusursuz ("good") eğitim görüntülerini görür. Test sırasında her görüntüyü skorlar ve
piksel düzeyinde bir anomali haritası üretir; bu haritaları ısı haritası olarak kaydederiz.

Proje kökünden çalıştırın:
    python -m anomaly_lab.train_image --category bottle --model patchcore
"""

import argparse
import csv
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np

from anomaly_lab.heatmap import save_panel, to_numpy

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MVTec AD üzerinde bir görüntü anomali modelini eğitir ve değerlendirir")
    p.add_argument("--category", default="bottle",
                   help="MVTec AD kategorisi, örn. bottle, hazelnut, screw, carpet")
    p.add_argument("--model", choices=["patchcore", "padim"], default="patchcore")
    p.add_argument("--backbone", default="resnet18",
                   help="Önceden eğitilmiş öznitelik çıkarıcı (resnet18 CPU'da hızlı; wide_resnet50_2 daha güçlü)")
    p.add_argument("--coreset", type=float, default=0.01,
                   help="PatchCore hafıza bankası örnekleme oranı (küçük = daha hızlı, daha az bellek). "
                        "0.01, bottle'da doğruluğu tamamen koruyor ve 0.1'e göre ~8 kat hızlı eğitiliyor")
    p.add_argument("--data-root", default=str(PROJECT_ROOT / "datasets" / "MVTecAD"))
    p.add_argument("--out", default=str(PROJECT_ROOT / "outputs"))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=0, help="Windows'ta güvenli seçim 0")
    p.add_argument("--heatmaps-per-type", type=int, default=4,
                   help="Her kusur türü (ve 'good') için kaç ısı haritası kaydedileceği")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-split", choices=["synthetic", "same_as_test"], default="synthetic",
                   help="Skor normalizasyonunun ve eşiğin nerede öğrenileceği. 'synthetic': eğitim görüntülerinden "
                        "ayrılan bir kısım, yarısına sentetik (Perlin gürültüsü) kusur eklenir; test seti ayar için "
                        "hiç kullanılmaz. 'same_as_test': anomalib varsayılanı, test setinin kendisine göre ayarlanır "
                        "(bu durumda F1 gibi eşiğe dayalı metrikler iyimser çıkar)")
    p.add_argument("--val-ratio", type=float, default=0.2,
                   help="Sentetik doğrulama seti için ayrılan eğitim görüntüsü oranı")
    p.add_argument("--max-false-alarm", type=float, default=0.05,
                   help="--val-split synthetic ile yapılan bir çalıştırmadan sonra alarm eşiğini, ayrılan sağlam "
                        "eğitim görüntülerinin en fazla bu oranı alarm verecek şekilde belirler (anomaly_lab.calibrate)")
    p.add_argument("--augment-copies", type=int, default=1,
                   help="Eğitim setini kaç kopya göreceği: 0. kopya orijinal, diğerleri zararsız değişikliklerle "
                        "(ayna, küçük dönme, parlaklık, kaydırma, gürültü; anomaly_lab.augment). 1 = artırma yok")
    p.add_argument("--clean", action="store_true",
                   help="Önce bu çalıştırmanın eski anomalib checkpoint'lerini siler; yalnızca yenisi kalır")
    return p.parse_args(argv)


def run_name(model: str, backbone: str, coreset: float, val_split: str = "same_as_test",
             val_ratio: float = 0.2, augment_copies: int = 1) -> str:
    """Bir çalıştırmanın klasör adı; sonucu değiştiren her ayar adın parçasıdır.

    Test setine göre ayarlanan çalıştırmalar (anomalib varsayılanı) eski, eksiz adlarını korur.
    """
    name = f"{model}_{backbone}" + (f"_coreset{coreset}" if model == "patchcore" else "")
    if val_split == "synthetic":
        name += f"_valsynth{val_ratio}"
    if augment_copies > 1:
        name += f"_aug{augment_copies}"
    return name


def relative_path(path, root) -> str:
    """Bir kök klasöre (örn. veri seti kökü) göre göreli yol, '/' ayırıcılı; böylece scores.csv taşınabilir."""
    p = Path(path)
    try:
        p = p.resolve().relative_to(Path(root).resolve())
    except ValueError:
        pass  # kökün altında değil: olduğu gibi bırak
    return p.as_posix()


def build_model(name: str, backbone: str, coreset: float):
    from anomalib.models import Padim, Patchcore

    if name == "patchcore":
        return Patchcore(backbone=backbone, layers=["layer2", "layer3"], coreset_sampling_ratio=coreset)
    return Padim(backbone=backbone, layers=["layer1", "layer2", "layer3"])


def field(batch: Any, name: str):
    """Bir anomalib batch nesnesinden (v2) ya da sözlükten (eski sürümler) bir alanı okur."""
    if isinstance(batch, dict):
        return batch.get(name)
    return getattr(batch, name, None)


def collect_rows(batches: Iterable[Any]) -> List[Dict[str, Any]]:
    """Tahmin batch'lerini görüntü başına bir satıra açar."""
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
                "defect_type": Path(path).parent.name,          # klasör adı: good, broken_large, ...
                "score": float(np.ravel(scores)[i]),
                "gt_label": int(np.ravel(gt_labels)[i]) if gt_labels is not None else None,
                "pred_label": int(np.ravel(pred_labels)[i]) if pred_labels is not None else None,
                "anomaly_map": to_numpy(maps[i]) if maps is not None else None,
                "gt_mask": to_numpy(gt_masks[i]) if gt_masks is not None else None,
            })
    return rows


def image_auroc(rows: List[Dict[str, Any]]) -> float:
    """Kütüphanenin değerini çapraz kontrol etmek için kendi hesapladığımız görüntü düzeyi AUROC."""
    from sklearn.metrics import roc_auc_score

    labels = [r["gt_label"] for r in rows]
    if None in labels or len(set(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, [r["score"] for r in rows]))


def save_heatmaps(rows: List[Dict[str, Any]], out_dir: Path, per_type: int) -> int:
    """Her kusur türünün en yüksek skorlu örneklerini kaydeder; tüm görüntüler için tek bir renk ölçeği."""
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
    run_dir = (Path(args.out) / "image" / args.category
               / run_name(args.model, args.backbone, args.coreset, args.val_split, args.val_ratio,
                          args.augment_copies))
    if args.clean and (run_dir / "anomalib").exists():
        shutil.rmtree(run_dir / "anomalib")
    if (run_dir / "heatmaps").exists():
        shutil.rmtree(run_dir / "heatmaps")   # eski bir çalıştırmanın ısı haritaları yenilerle karışmasın
    run_dir.mkdir(parents=True, exist_ok=True)

    datamodule_cls, extra = MVTecAD, {}
    if args.augment_copies > 1:
        from anomaly_lab.augment import augmented_datamodule_class

        datamodule_cls = augmented_datamodule_class(MVTecAD)
        extra = {"copies": args.augment_copies, "augment_seed": args.seed}
    datamodule = datamodule_cls(root=args.data_root, category=args.category,
                                train_batch_size=args.batch_size, eval_batch_size=args.batch_size,
                                num_workers=args.num_workers,   # kategori ilk çalıştırmada indirilir
                                val_split_mode=args.val_split, val_split_ratio=args.val_ratio, seed=args.seed,
                                **extra)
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
            row = {k: r[k] for k in writer.fieldnames}
            row["image_path"] = relative_path(r["image_path"], args.data_root)
            writer.writerow(row)

    checkpoint = engine.best_model_path
    summary = {
        "category": args.category,
        "model": args.model,
        "backbone": args.backbone,
        "coreset": args.coreset if args.model == "patchcore" else None,
        "seed": args.seed,
        "val_split": args.val_split,
        "val_ratio": args.val_ratio if args.val_split == "synthetic" else None,
        "augment_copies": args.augment_copies,
        "checkpoint": relative_path(checkpoint, run_dir) if checkpoint else None,
        "anomalib_metrics": {k: to_jsonable(v) for d in (test_metrics or []) for k, v in d.items()},
        "our_image_auroc": image_auroc(rows),
        "test_images": len(rows),
        "fit_seconds": round(fit_seconds, 1),
        "ms_per_test_image": round(1000 * predict_seconds / max(1, len(rows)), 1),
        "heatmaps_saved": n_heatmaps,
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.val_split == "synthetic":
        from anomaly_lab.calibrate import calibrate_run

        summary["calibrated_threshold"] = calibrate_run(run_dir, args.max_false_alarm, args.data_root)
        (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSonuçlar şuraya yazıldı: {run_dir}")


if __name__ == "__main__":
    main()
