"""Yerel Gradio arayüzü: kaydedilmiş sonuçları gezin ve eğitilmiş bir modeli herhangi bir görüntüde test edin.

Proje kökünden çalıştırın:
    python -m anomaly_lab.app
ardından http://127.0.0.1:7860 adresini açın.

"Sonuçlar" sekmesi: outputs/ içindeki her çalıştırmanın metrikleri; seçilen çalıştırmanın skor dağılımı
                    ve kaydedilmiş ısı haritaları.
"Test" sekmesi:     bir çalıştırma seçin, görüntü yükleyin ya da MVTec test setinden seçin; skor ve ısı
                    haritasını alın.
"""

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from anomaly_lab.heatmap import normalize_map, overlay, plt, resize_map, to_numpy

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = PROJECT_ROOT / "outputs" / "image"
DATA_ROOT = PROJECT_ROOT / "datasets" / "MVTecAD"


# ---------------------------------------------------------------- diskteki sonuçlar (torch gerekmez)

def discover_runs(outputs: Path = OUTPUTS) -> Dict[str, Path]:
    """metrics.json dosyası olan her çalıştırma için 'kategori / çalıştırma_adı' -> çalıştırma klasörü."""
    return {f"{p.parent.parent.name} / {p.parent.name}": p.parent
            for p in sorted(Path(outputs).glob("*/*/metrics.json"))}


def load_metrics(run_dir: Path) -> Dict[str, Any]:
    return json.loads((Path(run_dir) / "metrics.json").read_text(encoding="utf-8"))


def coreset_from_name(run_dir: Path) -> Optional[float]:
    m = re.search(r"_coreset([0-9.]+)", Path(run_dir).name)
    return float(m.group(1)) if m else None


def results_table(runs: Dict[str, Path]) -> List[List[Any]]:
    """Her çalıştırma için bir satır; sütun sırası RESULT_COLUMNS ile aynı."""
    rows = []
    for run_dir in runs.values():
        m = load_metrics(run_dir)
        a = m.get("anomalib_metrics", {})
        coreset = m.get("coreset", coreset_from_name(run_dir))
        rows.append([
            m["category"], m["model"], m["backbone"],
            f"{coreset:g}" if coreset is not None else "",
            round(a.get("image_AUROC", float("nan")), 3),
            round(a.get("image_F1Score", float("nan")), 3),
            round(a.get("pixel_AUROC", float("nan")), 3),
            round(a.get("pixel_F1Score", float("nan")), 3),
            m.get("fit_seconds"), m.get("ms_per_test_image"),
        ])
    return rows


RESULT_COLUMNS = ["Kategori", "Model", "Backbone", "Coreset", "Image AUROC", "Image F1",
                  "Pixel AUROC", "Pixel F1", "Eğitim (s)", "ms / görüntü"]


def load_scores(run_dir: Path) -> List[Dict[str, Any]]:
    with open(Path(run_dir) / "scores.csv", encoding="utf-8") as fh:
        return [{**r, "score": float(r["score"]), "gt_label": int(r["gt_label"])} for r in csv.DictReader(fh)]


def find_checkpoint(run_dir: Path) -> Optional[Path]:
    """metrics.json'ın gösterdiği checkpoint; eski çalıştırmalarda en yeni vN klasörü."""
    run_dir = Path(run_dir)
    recorded = load_metrics(run_dir).get("checkpoint")
    if recorded and (run_dir / recorded).exists():
        return run_dir / recorded
    found = list(run_dir.glob("anomalib/*/*/*/v*/weights/lightning/model.ckpt"))
    if not found:
        return None
    return max(found, key=lambda p: int(re.sub(r"\D", "", p.parents[2].name) or -1))


def run_threshold(run_dir: Path) -> Tuple[float, str]:
    """Bir çalıştırmanın karar eşiği ve eşiğin nereden geldiği.

    threshold.json (anomaly_lab.calibrate: yalnızca ayrılan sağlam görüntülerden belirlenir), anomalib'in
    kendi eşiğine (normalizasyondan sonra 0.5) göre önceliklidir.
    """
    f = Path(run_dir) / "threshold.json"
    if f.exists():
        c = json.loads(f.read_text(encoding="utf-8"))
        return float(c["threshold"]), c["rule"]
    split = load_metrics(run_dir).get("val_split", "same_as_test")
    source = "test setine göre ayarlandı" if split == "same_as_test" else f"anomalib, {split} doğrulama"
    return 0.5, source


def score_histogram(scores: List[Dict[str, Any]], title: str, threshold: float = 0.5):
    """Sağlam ve kusurlu test görüntülerinin skor dağılımı; çalıştırmanın karar eşiğiyle birlikte."""
    fig, ax = plt.subplots(figsize=(6, 3.4))
    bins = np.linspace(0, 1, 31)
    good = [r["score"] for r in scores if r["gt_label"] == 0]
    bad = [r["score"] for r in scores if r["gt_label"] == 1]
    ax.hist(good, bins=bins, alpha=0.7, label=f"sağlam (n={len(good)})", color="#2a9d8f")
    ax.hist(bad, bins=bins, alpha=0.7, label=f"kusurlu (n={len(bad)})", color="#e76f51")
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1, label=f"eşik {threshold:.3f}")
    ax.set_xlabel("anomali skoru")
    ax.set_ylabel("görüntü sayısı")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def per_type_summary(scores: List[Dict[str, Any]], threshold: float = 0.5) -> List[List[Any]]:
    """Kusur türü başına: görüntü sayısı, ortalama skor ve eşikte doğru sınıflandırılan görüntü sayısı."""
    out = []
    for t in sorted({r["defect_type"] for r in scores}, key=lambda t: (t != "good", t)):
        items = [r for r in scores if r["defect_type"] == t]
        correct = sum((r["score"] >= threshold) == bool(r["gt_label"]) for r in items)
        out.append([t, len(items), round(float(np.mean([r["score"] for r in items])), 3),
                    f"{correct}/{len(items)}"])
    return out


def list_test_images(category: str, data_root: Path = DATA_ROOT) -> Dict[str, Path]:
    """Bir kategorinin MVTec test seti için 'kusur_türü/000.png' -> dosya yolu."""
    root = Path(data_root) / category / "test"
    return {f"{p.parent.name}/{p.name}": p for p in sorted(root.glob("*/*.png"))}


def gt_mask_path(image_path: Path) -> Optional[Path]:
    """MVTec maskeleri test/ klasörünün yanında ground_truth/<tür>/<ad>_mask.png olarak saklar."""
    p = Path(image_path)
    if p.parent.parent.name != "test":
        return None
    mask = p.parent.parent.parent / "ground_truth" / p.parent.name / f"{p.stem}_mask.png"
    return mask if mask.exists() else None


# ---------------------------------------------------------------- çıkarım

_MODELS: Dict[Path, Any] = {}


def load_model(checkpoint: Path):
    """Bir PatchCore / PaDiM checkpoint'ini bir kez yükler ve bellekte tutar."""
    checkpoint = Path(checkpoint)
    if checkpoint not in _MODELS:
        from anomalib.models import Padim, Patchcore

        cls = Patchcore if "Patchcore" in checkpoint.parts else Padim
        model = cls.load_from_checkpoint(str(checkpoint), map_location="cpu")
        model.eval()
        _MODELS[checkpoint] = model
    return _MODELS[checkpoint]


def predict(model, image: Image.Image) -> Dict[str, Any]:
    """Tek bir RGB görüntüyü skorlar. Skor ve harita anomalib tarafından normalize edilir: 0.5 karar eşiğidir."""
    import torch

    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        # model(x) değil: onun forward'u *dışa aktarım* dönüşümünü (antialias'sız yeniden boyutlandırma)
        # kullanır ve skorları kaydırır. Eğitim/testteki dönüşümün aynısını uygula, sonra model + son işleme.
        transform = getattr(model.pre_processor, "transform", None) if model.pre_processor else None
        if transform is not None:
            x = transform(x)
        out = model.model(x)
        if model.post_processor:
            out = model.post_processor(out)
    score = float(np.ravel(to_numpy(out.pred_score))[0])
    label = out.pred_label
    is_anomalous = bool(np.ravel(to_numpy(label))[0]) if label is not None else score >= 0.5
    return {"score": score, "anomalous": is_anomalous, "anomaly_map": np.squeeze(to_numpy(out.anomaly_map))}


def heatmap_overlay(image: Image.Image, amap: np.ndarray) -> np.ndarray:
    """Sabit 0..1 ölçekli ısı haritası; böylece renkler her görüntüde aynı anlama gelir (0.5 = eşik)."""
    rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    return overlay(rgb, resize_map(normalize_map(amap, 0.0, 1.0), (w, h)))


# ---------------------------------------------------------------- arayüz

def build_ui(runs: Dict[str, Path]):
    import gradio as gr

    run_names = list(runs)
    default_run = run_names[0] if run_names else None

    def show_run(name):
        if not name:
            return None, [], []
        run_dir = runs[name]
        scores = load_scores(run_dir)
        threshold, _ = run_threshold(run_dir)
        heatmaps = [(str(p), p.stem) for p in sorted((run_dir / "heatmaps").glob("*.png"))]
        return score_histogram(scores, name, threshold), per_type_summary(scores, threshold), heatmaps

    def run_info(name):
        if not name:
            return gr.update(choices=[], value=None), "Çalıştırma seçilmedi."
        run_dir = runs[name]
        m = load_metrics(run_dir)
        ckpt = find_checkpoint(run_dir)
        choices = list(list_test_images(m["category"]))
        threshold, rule = run_threshold(run_dir)
        info = (f"**{m['category']}** üzerinde **{m['model']}** · image AUROC "
                f"{m['anomalib_metrics'].get('image_AUROC', float('nan')):.3f}  \n"
                f"eşik **{threshold:.3f}** ({rule})  \n"
                f"checkpoint: `{ckpt.relative_to(PROJECT_ROOT).as_posix() if ckpt else 'bulunamadı'}`")
        return gr.update(choices=choices, value=choices[0] if choices else None), info

    def run_test(name, uploaded, example):
        if not name:
            raise gr.Error("Önce bir çalıştırma seçin.")
        run_dir = runs[name]
        ckpt = find_checkpoint(run_dir)
        if ckpt is None:
            raise gr.Error(f"{run_dir} içinde checkpoint bulunamadı")
        mask_img = None
        if uploaded is not None:
            image, source = uploaded, "yüklenen görüntü"
        elif example:
            images = list_test_images(load_metrics(run_dir)["category"])
            if example not in images:
                raise gr.Error(f"{example} bu çalıştırmanın kategorisine ait bir test görüntüsü değil.")
            path = images[example]
            image, source = Image.open(path), example
            mask = gt_mask_path(path)
            mask_img = np.asarray(Image.open(mask).convert("RGB")) if mask else None
        else:
            raise gr.Error("Bir görüntü yükleyin ya da bir test görüntüsü seçin.")
        result = predict(load_model(ckpt), image)
        threshold, rule = run_threshold(run_dir)
        verdict = "KUSURLU" if result["score"] >= threshold else "normal"
        text = (f"### {verdict}\nskor = **{result['score']:.3f}** (eşik {threshold:.3f}: {rule})  \n"
                f"kaynak: {source}  \nmodel: {name}")
        if mask_img is None and example and example.startswith("good/"):
            text += "  \ngerçek durum: sağlam (kusur yok)"
        return text, heatmap_overlay(image, result["anomaly_map"]), mask_img

    with gr.Blocks(title="Anomaly Lab") as demo:
        gr.Markdown("# Anomaly Lab\nMVTec AD üzerinde gözetimsiz görüntü anomali tespiti; "
                    "modeller yalnızca kusursuz görüntülerle eğitildi.")
        with gr.Tab("Sonuçlar"):
            gr.Dataframe(value=results_table(runs), headers=RESULT_COLUMNS, interactive=False)
            run_pick = gr.Dropdown(run_names, value=default_run, label="Çalıştırma")
            with gr.Row():
                hist = gr.Plot(label="Skor dağılımı")
                per_type = gr.Dataframe(headers=["Kusur türü", "Görüntü", "Ortalama skor", "Doğru"],
                                        interactive=False, label="Kusur türüne göre")
            gallery = gr.Gallery(label="Kaydedilmiş ısı haritaları (her türün en yüksek skorluları)",
                                 columns=2, height="auto")
            run_pick.change(show_run, run_pick, [hist, per_type, gallery])
            demo.load(show_run, run_pick, [hist, per_type, gallery])

        with gr.Tab("Test"):
            with gr.Row():
                with gr.Column(scale=1):
                    test_run = gr.Dropdown(run_names, value=default_run, label="Model (çalıştırma)")
                    info = gr.Markdown()
                    first = list(list_test_images(load_metrics(runs[default_run])["category"])) if default_run else []
                    example = gr.Dropdown(first, value=first[0] if first else None, allow_custom_value=True,
                                          label="MVTec test görüntüsü (görüntü yüklenmezse kullanılır)")
                    uploaded = gr.Image(type="pil", label="…ya da kendi görüntünüzü yükleyin", sources=["upload"])
                    go = gr.Button("Anomali tespit et", variant="primary")
                with gr.Column(scale=2):
                    verdict = gr.Markdown()
                    with gr.Row():
                        heat = gr.Image(label="Anomali ısı haritası (piksel ölçeği 0..1, anomalib piksel eşiği 0.5)")
                        mask = gr.Image(label="Gerçek kusur maskesi")
            test_run.change(run_info, test_run, [example, info])
            demo.load(run_info, test_run, [example, info])
            go.click(run_test, [test_run, uploaded, example], [verdict, heat, mask])
    return demo


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Sonuçları tarayıcıda gezin ve anomali modellerini test edin")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args(argv)
    runs = discover_runs()
    if not runs:
        print(f"{OUTPUTS} içinde çalıştırma bulunamadı. Önce bir model eğitin: python -m anomaly_lab.train_image")
    build_ui(runs).launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()
