"""Alarm eşiğini yalnızca sağlam görüntülerden belirler: "sağlam parçaların en fazla %5'inde alarm ver".

anomalib eşiğini kusur içeren bir doğrulama setinden öğrenir (varsayılan olarak test setinden ya da
--val-split synthetic ile Perlin gürültüsüyle üretilmiş sentetik kusurlardan). Gerçek kusurlar her
ikisinden de çok farklı görünebilir (örneğin vidalardaki küçük diş çizikleri) ve eşik yanlış yere oturur.

Burada eşik, modelin hiç görmediği sağlam görüntülerin skorlarının %95'lik dilimidir: train_image.py'nin
doğrulama için ayırdığı eğitim görüntüleri (--val-split synthetic). Eşik seçilirken ne kusurlu ne de test
görüntüsü kullanılır; bu yüzden bu eşikte ölçülen test metrikleri dürüsttür. Kusurun nadir, sağlam parçanın
bol olduğu fabrikalarda eşik de genelde bu şekilde belirlenir.

Proje kökünden çalıştırın (--val-split synthetic ile eğitilmiş çalıştırmalar için):
    python -m anomaly_lab.calibrate --run "screw / patchcore_resnet18_coreset0.01_valsynth0.2"
    python -m anomaly_lab.calibrate --all
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def threshold_for_false_alarm_rate(good_scores: Sequence[float], max_false_alarm: float) -> float:
    """Bu sağlam skorların en fazla `max_false_alarm` kadarının >= olacağı en küçük eşik.

    Eşik, k = floor(max_false_alarm * n) olmak üzere en yüksek k'ıncı skorun hemen üstüne oturur;
    böylece en yüksek k sağlam skor alarm verir, geri kalanı vermez.
    """
    s = np.sort(np.asarray(good_scores, float))[::-1]
    if len(s) == 0:
        raise ValueError("En az bir sağlam görüntü skoru gerekli")
    k = int(np.floor(max_false_alarm * len(s)))
    return float(np.nextafter(s[k], np.inf))       # en yüksek (k+1)'inci skorun tam üstünde


def evaluate(scores: Sequence[float], labels: Sequence[int], threshold: float) -> Dict[str, float]:
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    pred = s >= threshold
    tp, fp = int(np.sum(pred & (y == 1))), int(np.sum(pred & (y == 0)))
    fn, tn = int(np.sum(~pred & (y == 1))), int(np.sum(~pred & (y == 0)))
    return {
        "recall": round(tp / max(1, tp + fn), 3),             # yakalanan kusurların oranı
        "false_alarm_rate": round(fp / max(1, fp + tn), 3),   # alarm verilen sağlam parçaların oranı
        "precision": round(tp / max(1, tp + fp), 3),
        "f1": round(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn), 3),
        "missed_defects": fn,
        "false_alarms": fp,
    }


def holdout_good_images(category: str, data_root: Path, val_ratio: float, seed: int) -> List[Path]:
    """train_image.py'nin doğrulama için ayırdığı eğitim görüntüleri (aynı bölme, aynı seed)."""
    from anomalib.data import MVTecAD

    dm = MVTecAD(root=str(data_root), category=category, val_split_mode="synthetic",
                 val_split_ratio=val_ratio, seed=seed, num_workers=0)
    dm.setup()
    held_out = set(dm.val_data.source_samples.image_path)
    assert not held_out & set(dm.train_data.samples.image_path), "ayrılan görüntüler eğitim setiyle örtüşüyor"
    return sorted(Path(p) for p in held_out)


def calibrate_run(run_dir: Path, max_false_alarm: float = 0.05, data_root: Path = None,
                  model=None) -> Dict:
    """Ayrılan sağlam görüntüleri skorlar, eşiği belirler, test setinde değerlendirir, threshold.json yazar."""
    from PIL import Image

    from anomaly_lab.app import DATA_ROOT, find_checkpoint, load_metrics, load_model, load_scores, predict

    run_dir = Path(run_dir)
    m = load_metrics(run_dir)
    if m.get("val_split") != "synthetic":
        raise ValueError(f"{run_dir.name} --val-split synthetic ile eğitilmemiş: ayrılmış sağlam görüntü yok")
    data_root = Path(data_root or DATA_ROOT)
    model = model or load_model(find_checkpoint(run_dir))

    held_out = holdout_good_images(m["category"], data_root, m["val_ratio"], m["seed"])
    good_scores = [predict(model, Image.open(p).convert("RGB"))["score"] for p in held_out]
    threshold = threshold_for_false_alarm_rate(good_scores, max_false_alarm)

    rows = load_scores(run_dir)
    scores, labels = [r["score"] for r in rows], [r["gt_label"] for r in rows]
    result = {
        "rule": f"ayrılan sağlam görüntülerde en fazla %{max_false_alarm * 100:g} alarm",
        "max_false_alarm": max_false_alarm,
        "threshold": threshold,   # yuvarlanmaz: eşiğe çok yakın skorların kararı değişmesin
        "held_out_good_images": len(held_out),
        "held_out_good_score_mean": round(float(np.mean(good_scores)), 3),
        "test_at_calibrated_threshold": evaluate(scores, labels, threshold),
        "test_at_anomalib_threshold": evaluate(scores, labels, 0.5),
    }
    (run_dir / "threshold.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def print_result(name: str, r: Dict) -> None:
    c, a = r["test_at_calibrated_threshold"], r["test_at_anomalib_threshold"]
    print(f"\n=== {name}\n{r['rule']} ({r['held_out_good_images']} görüntü) -> eşik {r['threshold']:.3f}")
    print("                          eşik  yakalama  yanlış alarm  kesinlik    F1")
    print(f"   anomalib (sentetik)   {0.5:7.3f}  {a['recall']:8.1%}  {a['false_alarm_rate']:12.1%}  "
          f"{a['precision']:8.3f}  {a['f1']:.3f}")
    print(f"   yalnızca sağlamlar    {r['threshold']:7.3f}  {c['recall']:8.1%}  {c['false_alarm_rate']:12.1%}  "
          f"{c['precision']:8.3f}  {c['f1']:.3f}")


def main(argv=None) -> None:
    from anomaly_lab.app import discover_runs, load_metrics

    p = argparse.ArgumentParser(description="Alarm eşiğini yalnızca ayrılan sağlam görüntülerden belirler")
    p.add_argument("--run", help='örn. "screw / patchcore_resnet18_coreset0.01_valsynth0.2"')
    p.add_argument("--all", action="store_true", help="--val-split synthetic ile eğitilmiş tüm çalıştırmalar")
    p.add_argument("--max-false-alarm", type=float, default=0.05)
    args = p.parse_args(argv)

    runs = {n: d for n, d in discover_runs().items() if load_metrics(d).get("val_split") == "synthetic"}
    if not (args.run or args.all):
        print("--val-split synthetic ile eğitilmiş çalıştırmalar:\n  " + "\n  ".join(runs))
        return
    selected = runs if args.all else {args.run: runs[args.run]}
    for name, run_dir in selected.items():
        print_result(name, calibrate_run(run_dir, args.max_false_alarm))
    print("\nHer çalıştırma klasörüne threshold.json kaydedildi.")


if __name__ == "__main__":
    main()
