"""Eğitilmiş bir model "normal"in neye benzediğini öğrenmek yerine verisini ezberliyor mu?

train_image.py'nin ürettiği bir çalıştırma üzerinde üç test (yeniden eğitim gerekmez):

A. Görülen ve görülmemiş sağlam görüntüler.
   Eğitim görüntülerini (eğitimde görüldü) ve test setindeki sağlam görüntüleri (hiç görülmedi) skorla.
   (--val-split synthetic ile eğitim görüntülerinin %20'si doğrulama için ayrılmıştı; yani örneklenen
   "görülen" görüntülerin birkaçı aslında hafıza bankasında değildi. Bu yalnızca farkı küçültebilir.)
   Model yalnızca ezberlediyse, görülmemiş sağlam görüntüler görülenlerden çok daha yüksek skor alır ve
   kusur skorlarına yaklaşır. AUROC(görülen ve görülmemiş sağlam) 0.5 = fark yok, 1.0 = tamamen ayrılabilir.

B. Eşik sızıntısı.
   anomalib'in MVTecAD varsayılanı (val_split_mode=SAME_AS_TEST) skor normalizasyonunu ve karar eşiğini
   test setinin kendisinden öğrenir; bu yüzden eşiğe dayalı metrikler (F1), ayarlandıkları veride ölçülür.
   Image F1'i dürüst biçimde yeniden tahmin ederiz: eşiği test setinin rastgele bir yarısında seç, F1'i
   diğer yarısında ölç, tekrarla. AUROC eşik kullanmadığı için etkilenmez.

C. Zararsız değişikliklere dayanıklılık.
   Sağlam test görüntülerinde küçük ayna çevirmeler, dönmeler, parlaklık değişiklikleri, kaydırmalar ve
   gürültü kusur değildir. Tam pozu/ışığı ezberlemiş bir model bunları yanlış alarma çevirir.

Alarm oranları (A ve C) ve B'deki "bu eşikteki F1", çalıştırmanın kendi karar eşiğiyle ölçülür:
threshold.json varsa oradaki kalibre edilmiş eşik (yalnızca ayrılan sağlam görüntülerden), yoksa
anomalib'in 0.5 eşiği.

Proje kökünden çalıştırın:
    python -m anomaly_lab.memorization --run "bottle / patchcore_resnet18_coreset0.01"
    python -m anomaly_lab.memorization --all
"""

import argparse
import json
import random
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import numpy as np
from PIL import Image, ImageEnhance

from anomaly_lab.app import (DATA_ROOT, discover_runs, find_checkpoint, load_metrics, load_model, load_scores,
                             predict, run_threshold)
from anomaly_lab.heatmap import plt

THRESHOLD = 0.5  # anomalib'in normalize edilmiş karar eşiği (threshold.json yoksa kullanılır)
NO_CHANGE = "değişiklik yok"


# ---------------------------------------------------------------- B: dürüst eşik (yalnızca numpy)

def f1_at(scores: np.ndarray, labels: np.ndarray, threshold: float) -> float:
    pred = scores >= threshold
    tp = int(np.sum(pred & (labels == 1)))
    fp = int(np.sum(pred & (labels == 0)))
    fn = int(np.sum(~pred & (labels == 1)))
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def best_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """Bu skorlarda en yüksek F1'i veren eşik (anomalib'in F1AdaptiveThreshold'unun yaptığı)."""
    candidates = np.unique(scores)
    return float(max(candidates, key=lambda t: f1_at(scores, labels, t)))


def cross_fitted_f1(scores: Sequence[float], labels: Sequence[int], repeats: int = 200,
                    seed: int = 0, threshold: float = THRESHOLD) -> Dict[str, float]:
    """Eşiği tabakalı bir yarıda ayarlayıp diğer yarıda ölçülen Image F1."""
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(repeats):
        fold = np.zeros(len(y), bool)
        for cls in (0, 1):
            idx = np.flatnonzero(y == cls)
            fold[rng.choice(idx, len(idx) // 2, replace=False)] = True
        for tune, evaluate in ((fold, ~fold), (~fold, fold)):
            out.append(f1_at(s[evaluate], y[evaluate], best_threshold(s[tune], y[tune])))
    return {
        "in_sample_f1_at_0.5": round(f1_at(s, y, THRESHOLD), 3),
        "f1_at_run_threshold": round(f1_at(s, y, threshold), 3),
        "in_sample_best_f1": round(f1_at(s, y, best_threshold(s, y)), 3),
        "cross_fitted_f1_mean": round(float(np.mean(out)), 3),
        "cross_fitted_f1_p05": round(float(np.percentile(out, 5)), 3),
        "all_defective_baseline_f1": round(f1_at(s, y, -np.inf), 3),
    }


def separability_auroc(low_group: Sequence[float], high_group: Sequence[float]) -> float:
    """P(high_group skoru > low_group skoru); 0.5 = ayırt edilemez."""
    a, b = np.asarray(low_group, float), np.asarray(high_group, float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    greater = (b[:, None] > a[None, :]).sum() + 0.5 * (b[:, None] == a[None, :]).sum()
    return float(greater / (len(a) * len(b)))


# ---------------------------------------------------------------- C: zararsız değişiklikler

def _reflect_padded(img: Image.Image, pad_frac: float = 0.25) -> Image.Image:
    """Görüntüyü aynalayarak doldurur; böylece döndürme / kaydırma kenarda hiçbir zaman düz dolgu rengi
    göstermez (düz bir köşe başlı başına bir anomalidir ve yanlış alarm olarak sayılırdı)."""
    arr = np.asarray(img.convert("RGB"))
    pad = int(max(img.size) * pad_frac)
    return Image.fromarray(np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="reflect"))


def _crop_center(big: Image.Image, size, offset=(0, 0)) -> Image.Image:
    w, h = size
    left = (big.width - w) // 2 - offset[0]
    top = (big.height - h) // 2 - offset[1]
    return big.crop((left, top, left + w, top + h))


def _rotate(img: Image.Image, degrees: float = 10.0) -> Image.Image:
    return _crop_center(_reflect_padded(img).rotate(degrees, resample=Image.BILINEAR), img.size)


def _shift(img: Image.Image, frac: float = 0.05) -> Image.Image:
    d = int(img.width * frac)
    return _crop_center(_reflect_padded(img), img.size, offset=(d, d))


def _noise(img: Image.Image, sigma: float = 8.0, seed: int = 0) -> Image.Image:
    arr = np.asarray(img.convert("RGB"), np.float32)
    arr += np.random.default_rng(seed).normal(0, sigma, arr.shape)
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


# Uyarı: nesne kareyi doldurduğunda (bottle) kaydırma, ağız kenarını görüntü sınırına iter ve ayna dolgu
# onu orada çoğaltır; bu yüzden 'kaydırma' yanlış alarmlarının bir kısmı bu dikişten gelir.
PERTURBATIONS: Dict[str, Callable[[Image.Image], Image.Image]] = {
    "yatay ayna": lambda im: im.transpose(Image.FLIP_LEFT_RIGHT),
    "10 derece döndürme": _rotate,
    "parlaklık +%20": lambda im: ImageEnhance.Brightness(im).enhance(1.2),
    "parlaklık -%20": lambda im: ImageEnhance.Brightness(im).enhance(0.8),
    "%5 kaydırma": _shift,
    "gürültü s=8": _noise,
}


# ---------------------------------------------------------------- rapor

def check_run(name: str, run_dir: Path, max_train: int, seed: int) -> Dict:
    m = load_metrics(run_dir)
    category = m["category"]
    model = load_model(find_checkpoint(run_dir))
    score = lambda img: predict(model, img)["score"]  # noqa: E731
    thr, thr_source = run_threshold(run_dir)

    rows = load_scores(run_dir)
    test_good = [r["score"] for r in rows if r["gt_label"] == 0]
    test_bad = [r["score"] for r in rows if r["gt_label"] == 1]

    # A: görülen eğitim görüntüleri (örneklem) ve görülmemiş sağlam test görüntüleri
    train_paths = sorted((DATA_ROOT / category / "train" / "good").glob("*.png"))
    random.Random(seed).shuffle(train_paths)
    train_paths = train_paths[:max_train]
    print(f"[{name}] A: {len(train_paths)} eğitim görüntüsü skorlanıyor ...")
    seen = [score(Image.open(p).convert("RGB")) for p in train_paths]

    # C: sağlam test görüntülerinde zararsız değişiklikler
    good_paths = [DATA_ROOT / r["image_path"] for r in rows if r["gt_label"] == 0]
    good_imgs = [Image.open(p).convert("RGB") for p in good_paths]
    print(f"[{name}] C: {len(PERTURBATIONS)} değişiklik x {len(good_imgs)} sağlam test görüntüsü ...")
    robustness = {}
    for pname, fn in PERTURBATIONS.items():
        changed = [score(fn(im)) for im in good_imgs]
        robustness[pname] = {
            "mean_score": round(float(np.mean(changed)), 3),
            "mean_change": round(float(np.mean(np.subtract(changed, test_good))), 3),
            "false_alarm_rate": round(float(np.mean(np.asarray(changed) >= thr)), 3),
        }

    report = {
        "run": name,
        "val_split": m.get("val_split", "same_as_test"),
        "threshold": round(thr, 4),
        "threshold_source": thr_source,
        "A_seen_vs_unseen": {
            "seen_train_good_mean": round(float(np.mean(seen)), 3),
            "unseen_test_good_mean": round(float(np.mean(test_good)), 3),
            "test_defective_mean": round(float(np.mean(test_bad)), 3),
            "auroc_seen_vs_unseen_good": round(separability_auroc(seen, test_good), 3),
            "auroc_unseen_good_vs_defective": round(separability_auroc(test_good, test_bad), 3),
            "seen_false_alarm_rate": round(float(np.mean(np.asarray(seen) >= thr)), 3),
            "unseen_false_alarm_rate": round(float(np.mean(np.asarray(test_good) >= thr)), 3),
        },
        "B_threshold": cross_fitted_f1([r["score"] for r in rows], [r["gt_label"] for r in rows], seed=seed,
                                       threshold=thr),
        "C_robustness_on_good_test_images": {
            NO_CHANGE: {"mean_score": round(float(np.mean(test_good)), 3), "mean_change": 0.0,
                        "false_alarm_rate": round(float(np.mean(np.asarray(test_good) >= thr)), 3)},
            **robustness,
        },
    }
    report["verdict"] = verdict(report)

    (run_dir / "memorization.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    save_figure(name, seen, test_good, test_bad, run_dir / "memorization.png", thr)
    return report


def verdict(r: Dict) -> List[str]:
    a, b = r["A_seen_vs_unseen"], r["B_threshold"]
    out = []
    gap = a["auroc_seen_vs_unseen_good"]
    if gap < 0.7:
        out.append(f"A: ezber belirtisi yok; görülmemiş sağlam görüntüler görülenler gibi skorlanıyor (AUROC {gap}).")
    elif a["auroc_unseen_good_vs_defective"] >= 0.9:
        out.append(f"A: eğitim görüntüleri görülmemiş sağlamlardan daha düşük skor alıyor (AUROC {gap}); "
                   f"hafıza bankalı / konum başına model için bu beklenen bir durum. Ama görülmemiş sağlam "
                   f"görüntüler kusurlulardan belirgin şekilde ayrı kalıyor "
                   f"(AUROC {a['auroc_unseen_good_vs_defective']}): model genelleştiriyor.")
    else:
        out.append(f"A: ezber var: görülmemiş sağlam görüntüler kusurlulara, eğitim görüntülerine olduğundan çok "
                   f"daha yakın (görülen ve görülmemiş AUROC {gap}, görülmemiş sağlam ve kusurlu "
                   f"{a['auroc_unseen_good_vs_defective']}).")
    if r.get("val_split", "same_as_test") == "same_as_test":
        drop = b["in_sample_f1_at_0.5"] - b["cross_fitted_f1_mean"]
        out.append(f"B: raporlanan Image F1 {b['in_sample_f1_at_0.5']} test setine göre ayarlanmış bir eşik "
                   f"kullanıyor; dürüst bir eşikle {b['cross_fitted_f1_mean']} ({drop:+.3f} iyimserlik); "
                   f"basit kural {b['all_defective_baseline_f1']}.")
    else:
        out.append(f"B: eşik test seti kullanılmadan belirlendi ({r['threshold_source']}, {r['threshold']}); "
                   f"bu eşikteki Image F1 {b['f1_at_run_threshold']} dürüst. Karşılaştırma için, test setinin "
                   f"yarısına göre ayarlanan bir eşik {b['cross_fitted_f1_mean']} verirdi; basit kural "
                   f"{b['all_defective_baseline_f1']}.")
    worst = max(((k, v) for k, v in r["C_robustness_on_good_test_images"].items() if k != NO_CHANGE),
                key=lambda kv: kv[1]["false_alarm_rate"])
    base = r["C_robustness_on_good_test_images"][NO_CHANGE]["false_alarm_rate"]
    out.append(f"C: en hassas değişiklik: {worst[0]}; sağlam görüntülerde yanlış alarm %{base * 100:.0f} -> "
               f"%{worst[1]['false_alarm_rate'] * 100:.0f}.")
    return out


def save_figure(name, seen, test_good, test_bad, out_path: Path, threshold: float = THRESHOLD) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    bins = np.linspace(0, 1, 31)
    ax.hist(seen, bins=bins, alpha=0.6, label=f"eğitim sağlam, görüldü (n={len(seen)})", color="#457b9d")
    ax.hist(test_good, bins=bins, alpha=0.6, label=f"test sağlam, görülmedi (n={len(test_good)})", color="#2a9d8f")
    ax.hist(test_bad, bins=bins, alpha=0.6, label=f"test kusurlu (n={len(test_bad)})", color="#e76f51")
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1, label=f"eşik {threshold:.3f}")
    ax.set_xlabel("anomali skoru")
    ax.set_ylabel("görüntü sayısı")
    ax.set_title(f"Görülen ve görülmemiş: {name}", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def print_report(r: Dict) -> None:
    a, b, c = r["A_seen_vs_unseen"], r["B_threshold"], r["C_robustness_on_good_test_images"]
    print(f"\n=== {r['run']}   (eşik {r['threshold']:.3f}: {r['threshold_source']})")
    print(f"A  ortalama skor  görülen eğitim sağlam {a['seen_train_good_mean']:.3f} | görülmemiş test sağlam "
          f"{a['unseen_test_good_mean']:.3f} | kusurlu {a['test_defective_mean']:.3f}")
    print(f"   AUROC görülen ve görülmemiş sağlam {a['auroc_seen_vs_unseen_good']:.3f} | "
          f"görülmemiş sağlam ve kusurlu {a['auroc_unseen_good_vs_defective']:.3f}")
    print(f"B  ({r.get('val_split', 'same_as_test')}) eşikte Image F1 {b['f1_at_run_threshold']:.3f} | "
          f"çapraz {b['cross_fitted_f1_mean']:.3f} (5. yüzdelik {b['cross_fitted_f1_p05']:.3f}) | "
          f"basit kural {b['all_defective_baseline_f1']:.3f}")
    print("C  değişiklik              ort. skor   değişim   yanlış alarm")
    for k, v in c.items():
        print(f"   {k:22s} {v['mean_score']:10.3f} {v['mean_change']:+9.3f} "
              f"{'%' + format(v['false_alarm_rate'] * 100, '.0f'):>14s}")
    for line in r["verdict"]:
        print("-> " + line)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Eğitilmiş çalıştırmalar için ezber / aşırı öğrenme testleri")
    p.add_argument("--run", help='örn. "bottle / patchcore_resnet18_coreset0.01" (bkz. --list)')
    p.add_argument("--all", action="store_true", help="outputs/ içindeki her çalıştırmayı test et")
    p.add_argument("--list", action="store_true")
    p.add_argument("--max-train", type=int, default=100, help="A testinde skorlanacak eğitim görüntüsü sayısı")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    runs = discover_runs()
    if args.list or not (args.run or args.all):
        print("Çalıştırmalar:\n  " + "\n  ".join(runs))
        return
    selected = runs if args.all else {args.run: runs[args.run]}
    reports = [check_run(n, d, args.max_train, args.seed) for n, d in selected.items()]
    for r in reports:
        print_report(r)
    print("\nHer çalıştırma klasörüne memorization.json ve memorization.png kaydedildi.")


if __name__ == "__main__":
    main()
