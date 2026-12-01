# Anomaly Lab

**Görüntülerde** (ürün kusurları) ve **makine seslerinde** (arızalar) gözetimsiz anomali tespiti.
Modeller **yalnızca normal örneklerle** eğitilir.

Gerçek fabrikalarda her kusur ya da arıza türünden yeterince örnek bulmak nadiren mümkündür. Bu modeller
"normal"in nasıl göründüğünü ya da duyulduğunu öğrenir ve bundan sapan her şeyi işaretler; daha önce hiç
görmedikleri kusur türleri de buna dahildir.

> Durum: geliştirme sürüyor. 1. hafta (görüntü) tamamlandı; aşağıdaki sonuçlar çalıştırmalar bittikçe dolduruluyor.

## Yol haritası

- [x] 1. hafta: tek bir MVTec AD kategorisinde görüntü anomali tespiti (PatchCore ve PaDiM), kusur ısı haritaları
- [ ] 2. hafta: döküm ürünü görüntüleri, "yalnızca normalle eğitilmiş" model ile gözetimli sınıflandırıcının karşılaştırması
- [ ] 3. hafta: makine sesi anomali tespiti (DCASE Task 2, tek makine türü), kendi autoencoder'ımız ile resmî baseline'ın karşılaştırması
- [ ] 4. hafta: ikisi için tek bir Gradio demosu, sonuç tablosu, rapor

## Sonuçlar

Omurga (backbone): resnet18 (ImageNet), dizüstü bilgisayar CPU'su, her ayar tek çalıştırma. PatchCore %1 coreset kullanıyor.

| Kategori | Model | Image AUROC | Pixel AUROC | Pixel F1 | Eğitim süresi | ms / görüntü |
| --- | --- | --- | --- | --- | --- | --- |
| bottle | PaDiM | 0.998 | 0.978 | 0.668 | 29 s | 136 |
| bottle | PatchCore | 1.000 | 0.978 | 0.668 | 130 s | 147 |
| screw | PaDiM | 0.759 | 0.974 | 0.206 | 47 s | 430* |
| screw | PatchCore | 0.949 | 0.985 | 0.385 | 612 s | 176 |

\* Muhtemelen arka plandaki yükten etkilendi; süreler tek çalıştırmadan ölçüldü.

**Bulgular**
- Kolay bir kategoride (bottle) iki model de neredeyse kusursuz; bu durumda daha ucuz olan PaDiM yeterli.
- Parçaların farklı açılarda durduğu screw kategorisinde PatchCore, PaDiM'i 19 AUROC puanı farkla geçiyor.
  PaDiM her piksel konumu için ayrı bir Gauss dağılımı modelliyor; PatchCore'un konumdan bağımsız hafıza
  bankası ise dönmeyi tolere ediyor.
- PaDiM'in screw'daki image F1 değeri (0.862), "her şey kusurlu" diyen basit bir kuralın (≈0.853) ancak
  biraz üstünde. Bunun nedeni test setinde 119 kusurlu ve yalnızca 41 sağlam görüntü olması.
- Kusurun yeri kötü bulunduğunda bile (pixel F1 0.21) Pixel AUROC yüksek kalıyor: kusurlar küçük olduğunda
  AUROC'u sayıca çok fazla olan kolay arka plan pikselleri belirliyor.

### Dürüst alarm eşiği: eşik seçilirken hiçbir test görüntüsü kullanılmıyor

Yukarıdaki tablo anomalib'in MVTecAD için varsayılan ayarıyla üretildi; bu ayar karar eşiğini test
setinin kendisinden öğreniyor. Modeller artık `--val-split synthetic` (varsayılan) ile eğitiliyor:
eğitim görüntülerinin %20'si ayrılıyor ve alarm eşiği, **ayrılan bu sağlam görüntülerin en fazla
%5'i alarm verecek** şekilde belirleniyor (`anomaly_lab/calibrate.py`). Eşik seçilirken ne kusurlu ne de
test görüntüsü kullanılıyor. Sağlam parçanın bol, kusurun nadir olduğu fabrikalarda eşik de genelde bu
şekilde belirlenir.

| Model | Eşiğin kaynağı | Yakalanan kusur | Sağlamlarda yanlış alarm | Image F1 |
| --- | --- | --- | --- | --- |
| bottle PaDiM | test seti (eski varsayılan) | %98 | %0 | 0.992 |
| | anomalib, sentetik kusurlar | %97 | %5 | 0.976 |
| | **ayrılan sağlamlarda ≤%5 alarm** | **%98** | **%15** | **0.969** |
| bottle PatchCore | test seti (eski varsayılan) | %100 | %0 | 1.000 |
| | anomalib, sentetik kusurlar | %100 | %0 | 1.000 |
| | **ayrılan sağlamlarda ≤%5 alarm** | **%100** | **%15** | **0.977** |
| screw PaDiM | test seti (eski varsayılan) | %98 | %83 | 0.867 |
| | anomalib, sentetik kusurlar | %58 | %17 | 0.708 |
| | **ayrılan sağlamlarda ≤%5 alarm** | **%24** | **%7** | **0.373** |
| screw PatchCore | test seti (eski varsayılan) | %99 | %27 | 0.952 |
| | anomalib, sentetik kusurlar | %50 | %2 | 0.667 |
| | **ayrılan sağlamlarda ≤%5 alarm** | **%76** | **%2** | **0.857** |

- Yeni ayarla Image AUROC neredeyse hiç değişmiyor (bottle 0.997 / 1.000, screw 0.754 / 0.954):
  değişen yalnızca eşiğin yeri.
- anomalib'in Perlin gürültüsüyle ürettiği sentetik kusurlar büyük ve belirgin; gerçek vida kusurları ise
  küçük çizikler. Bu sentetik kusurlardan öğrenilen eşik fazla yükseğe oturuyor ve gerçek kusurların
  yarısını kaçırıyor. Yalnızca sağlam görüntülerden belirlenen eşik ise %2 yanlış alarmla kusurların
  %76'sını yakalıyor.
- PaDiM, screw'da hiç görmediği sağlam vidaları kusurlulardan ayıramıyor: dürüst bir eşikle kusurların
  yalnızca %24'ünü yakalıyor. Önceki 0.867'lik F1 değeri, neredeyse her şeyi kusurlu işaretlemesinden geliyordu.
- Bottle'da test setinde yalnızca 20 sağlam görüntü var; bu yüzden 3 yanlış alarm %15'e denk geliyor.
  Ayrılan sağlam görüntüler ile test setindeki sağlam görüntüler benzer skorlar alıyor (medyan 0.405'e
  karşı 0.411). 41 ayrılmış görüntüde %95'lik dilim en yüksek 3. skora karşılık geldiği için eşik
  gürültülü. Daha fazla sağlam görüntü ayırmak eşiği daha kararlı hale getirir.
- Pixel F1 de düşüyor (örneğin bottle PatchCore'da 0.668 → 0.468): piksel eşiği artık gerçek test
  maskelerinden değil, sentetik kusurlardan öğreniliyor.

### PatchCore coreset karşılaştırması (bottle)

| Coreset | Hafıza bankası | Image AUROC | Pixel AUROC | Eğitim süresi | ms / görüntü |
| --- | --- | --- | --- | --- | --- |
| %10 | ~21.400 yama | 1.000 | 0.978 | 1209 s | 310 |
| %1 | ~2.140 yama | 1.000 | 0.978 | 130 s | 147 |
| %0,1 | ~210 yama | 0.994 | 0.974 | 32 s | 417* |

%1 coreset doğruluğu tamamen koruyor ve %10'a göre 9,3 kat daha hızlı eğitiliyor; %0,1'de doğruluk düşmeye başlıyor.

### Model ezber yapıyor mu? (`python -m anomaly_lab.memorization --all`)

Eğitilmiş modeller üzerinde, yeniden eğitim gerektirmeyen üç test. Her modelin sonuçları
`memorization.json` ve `memorization.png` dosyalarında.

| Model | Görülen ve görülmemiş sağlam (AUROC) | Görülmemiş sağlam ve kusurlu (AUROC) | Image F1: raporlanan → dürüst | En hassas zararsız değişiklik (sağlamlarda yanlış alarm) |
| --- | --- | --- | --- | --- |
| bottle PaDiM | 1.000 | 0.998 | 0.992 → 0.973 | parlaklık −%20, gürültü, kaydırma: %0 → %100 |
| bottle PatchCore %1 | 0.855 | 1.000 | 1.000 → 0.985 | yatay ayna çevirme: %0 → %90 |
| screw PaDiM | 1.000 | 0.759 | 0.867 → 0.849 | hiçbir değişiklik yapmadan bile %83 |
| screw PatchCore %1 | 0.820 | 0.949 | 0.952 → 0.939 | ayna çevirme %100, 10° döndürme %61 (önce %27) |

- **Görülen ve görülmemiş görüntüler**: Eğitim görüntüleri her zaman yeni sağlam görüntülerden daha düşük
  skor alıyor. Bu yöntemlerin doğasında var (PatchCore eğitim yamalarını saklıyor, PaDiM onlara bir Gauss
  dağılımı oturtuyor). Yeni sağlam görüntüler kusurlulardan uzak kaldığı sürece sorun değil. Bottle'da ve
  screw'daki PatchCore'da uzak kalıyorlar. **PaDiM ise screw'da ezber yapıyor**: yeni sağlam vidalar
  neredeyse kusurlular kadar yüksek skor alıyor (AUROC 0.76) ve bunların %83'ü yanlış alarm veriyor.
- **Eşik sızıntısı**: anomalib'in MVTecAD varsayılanı (`val_split_mode=SAME_AS_TEST`) skor normalizasyonunu
  ve eşiği test setinin kendisinden öğreniyor; bu yüzden yukarıdaki F1 değerleri yaklaşık 0.015–0.02
  iyimser. Eşik test setinin bir yarısında seçilip diğer yarısında ölçüldüğünde PaDiM'in screw'daki F1
  değeri (0.849), "her şey kusurlu" diyen basit kuralın (0.853) altına düşüyor. AUROC bundan etkilenmiyor.
- **Zararsız değişiklikler**: Modeller eğitim fotoğraflarındaki ışığı ve yerleşimi birebir öğrenmiş.
  Aynalanmış bir şişede ağız kenarındaki parlamalar yanıyor (ışık artık ters taraftan geliyor).
  Aynalanmış bir vida sol el dişli olur; bu aslında gerçek bir kusur da sayılabilir. Küçük dönmeleri
  PatchCore bottle'da tolere ediyor, screw'da ise yalnızca kısmen. Bottle'daki kaydırma etkisinin bir
  kısmı yapay (ağız kenarı görüntü sınırına dayanıyor ve dolgu tarafından aynalanıyor). Üretimde bu,
  sabit ışık ve fikstür kullanmak ya da modeli bu değişikliklerle eğitmek anlamına geliyor.

### Veri artırma: zararsız değişiklikleri eğitimde göstermek (`--augment-copies 4`)

Ezber testi C, modellerin ayna, ışık ve konum değişikliklerini kusur sandığını gösterdi. PatchCore ve
PaDiM gradyanla öğrenmez; ilk epoch'un sonunda hafızayı sabitler. Bu yüzden eğitim seti 4 kopya halinde
verildi: 0. kopya orijinal görüntüler, diğer üçünde her görüntüye rastgele ama seed'e bağlı zararsız
değişiklikler uygulandı (yatay ayna, ±10° dönme, ±%20 parlaklık, eksen başına ±%5 kaydırma, hafif
gürültü; kenarlar yansıtmayla doldurulur, bkz. `anomaly_lab/augment.py`). Klasör adına `_aug4` eki gelir.

Tablo, kalibre eşikte (ayrılan sağlam görüntülerde en fazla %5 alarm) sağlam test görüntülerinde yanlış
alarm oranlarını gösteriyor: artırmasız → 4 kopya artırmalı. Kalın: en az 30 puanlık iyileşme.

| Değişiklik | bottle PaDiM | bottle PatchCore | screw PaDiM | screw PatchCore |
| --- | --- | --- | --- | --- |
| değişiklik yok | %15 → %15 | %15 → %20 | %7 → %2 | %2 → %2 |
| yatay ayna | **%90 → %15** | **%100 → %20** | %20 → %2 | **%100 → %20** |
| 10° döndürme | %15 → %20 | %45 → %35 | **%49 → %5** | %17 → %2 |
| parlaklık +%20 | %15 → %15 | %15 → %30 | %7 → %2 | %7 → %5 |
| parlaklık −%20 | **%100 → %10** | %10 → %25 | %7 → %2 | %2 → %2 |
| %5 kaydırma | %100 → %100 | **%100 → %45** | %100 → %88 | %54 → %29 |
| gürültü | **%100 → %10** | **%65 → %15** | %7 → %2 | %5 → %5 |
| *Kusur yakalama (recall)* | %98 → %98 | %100 → %100 | %24 → %20 | %76 → %83 |
| *Image F1 (kalibre eşik)* | 0.969 → 0.969 | 0.977 → 0.969 | 0.373 → 0.333 | 0.857 → 0.904 |
| *Image AUROC* | 0.997 → 0.996 | 1.000 → 1.000 | 0.754 → 0.709 | 0.954 → 0.959 |
| *Eşik* | 0.448 → 0.457 | 0.482 → 0.490 | 0.574 → 0.586 | 0.455 → 0.514 |
| *Eğitim süresi* | 23 sn → 63 sn | 77 sn → 1509 sn | 37 sn → 101 sn | 190 sn → 3410 sn |

- **Bottle'da (iki modelde de) ve screw PatchCore'da artırma işe yarıyor.** Aynaya, gürültüye ve (PaDiM'de) karanlığa karşı
  yanlış alarmlar %65–100'den %10–20'ye iniyor; kusur yakalama düşmüyor. Screw PatchCore'da kusur
  yakalama bile artıyor (%76 → %83, F1 0.857 → 0.904): eşik test seti kullanılmadan, yalnızca sağlam
  görüntülerden seçildiğinden bu iyileşme dürüst.
- **Bedeli**: bottle PatchCore'da hiç değiştirilmemiş sağlam görüntülerde yanlış alarm %15 → %20 ve
  parlaklıkta biraz artış var (20 sağlam test görüntüsünde %5 = 1 görüntü). Asıl bedel süre: PatchCore'un
  coreset seçimi örnek sayısıyla karesel büyüdüğünden 4 kat veri, eğitimi ~20 kat uzatıyor (screw'da
  3 dk → 57 dk, CPU).
- **Screw PaDiM'deki "iyileşme" sahte.** Alarm oranları düşüyor ama model kusurların %80'ini zaten
  kaçırıyor (AUROC 0.75 → 0.71). Artırma, PaDiM'in screw'daki sorununu (vidalar her görüntüde farklı
  konumda; konum başına Gauss bunu modelleyemiyor) çözmüyor, kötüleştiriyor.
- **Kaydırma hâlâ en zayıf nokta.** C testi iki eksende birden tam %5 kaydırıyor; bu, eğitimdeki
  rastgele aralığın uç köşesi. Bottle'da ek olarak ağız kenarının görüntü sınırındaki yansıtma dikişi
  testi yapay olarak zorlaştırıyor.
- **Uyarı**: modeller C'de ölçülen değişikliklerin aynı türleriyle eğitildi, bu yüzden C'deki iyileşme
  kısmen beklenen bir sonuç. Asıl kazanç, kusur yakalamanın korunması (bottle) ya da artması (screw
  PatchCore).

## Kurulum

Python 3.11 ya da 3.12 öneriliyor.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install --upgrade pip
# 1) bilgisayarınıza uygun PyTorch'u kurun: https://pytorch.org/get-started/locally/
# 2) ardından geri kalanını:
pip install -r requirements.txt
pytest -q
```

## Çalıştırma

```bash
python -m anomaly_lab.train_image --category bottle --model patchcore --backbone resnet18
python -m anomaly_lab.train_image --category bottle --model padim
python -m anomaly_lab.train_image --category bottle --model patchcore --coreset 0.1   # coreset karşılaştırması
python -m anomaly_lab.train_image --category bottle --model padim --val-split same_as_test  # anomalib varsayılanı
python -m anomaly_lab.calibrate --all     # eşikleri yeniden belirle, örn. --max-false-alarm 0.02 ile
python -m anomaly_lab.train_image --category screw --model patchcore --augment-copies 4  # zararsız değişikliklerle eğit
```

Varsayılan ayarda (`--val-split synthetic`) eğitim görüntülerinin %20'si ayrılır: anomalib skor
normalizasyonunu bunlar üzerinde öğrenir (yarısına sentetik kusur eklenir). Eğitimden sonra alarm eşiği,
ayrılan sağlam görüntülerin en fazla %5'i alarm verecek şekilde belirlenir (`--max-false-alarm`;
`threshold.json` dosyasına kaydedilir ve arayüz tarafından kullanılır). Bu çalıştırmaların klasör adına
`_valsynth0.2` eki gelir.

PatchCore varsayılan olarak %1 coreset (`--coreset 0.01`) kullanır. Her çalıştırma
`outputs/image/<kategori>/<model>_<backbone>[_coreset<oran>]/` klasörüne şunları yazar: `metrics.json`
(hangi checkpoint'ten geldiğini de kaydeder), `scores.csv` (görüntü yolları veri seti köküne göre) ve
`heatmaps/`. Aynı ayarlarla yeniden çalıştırmak bu dosyaları değiştirir; o çalıştırmanın eski
checkpoint'lerini de silmek için `--clean` ekleyin.

Seçilen MVTec AD kategorisi ilk çalıştırmada otomatik olarak `datasets/` klasörüne indirilir.
VS Code'da aynı çalıştırmalar **Run and Debug** altında hazır.

## Sonuçları tarayıcıda görüntüleme ve test etme

```bash
python -m anomaly_lab.app      # ardından http://127.0.0.1:7860 adresini açın
```

- **Results**: `outputs/` içindeki her çalıştırmanın metrikleri; seçilen bir çalıştırmanın skor dağılımı
  (sağlam ve kusurlu), kusur türü başına doğruluğu ve kaydedilmiş ısı haritaları.
- **Test**: eğitilmiş bir model seçin, ardından MVTec test setinden bir görüntü seçin (gerçek kusur maskesi
  ısı haritasının yanında gösterilir) ya da kendi görüntünüzü yükleyin; anomali skorunu, kararı ve ısı
  haritasını görürsünüz.

Skorlar anomalib tarafından normalize edilir. Arayüz, çalıştırmanın `threshold.json` dosyası varsa onu
(ayrılan sağlam görüntülerden belirlenen eşik), yoksa anomalib'in 0.5 eşiğini kullanır.
Arayüz `scores.csv` içindeki skorları birebir üretir.

## Proje yapısı

```
anomaly_lab/
  heatmap.py        # anomali haritası -> renkli bindirme panelleri (torch gerekmez, birim testli)
  train_image.py    # anomalib ile eğitim / test / tahmin; metrikleri, skorları ve ısı haritalarını kaydeder
  app.py            # Gradio arayüzü: sonuçları gezin, eğitilmiş bir modeli herhangi bir görüntüde test edin
  memorization.py   # ezber testleri: görülen ve görülmemiş, eşik sızıntısı, zararsız değişiklikler
  calibrate.py      # yalnızca ayrılan sağlam görüntülerden alarm eşiği (en fazla %5 yanlış alarm)
  augment.py        # eğitim için zararsız veri artırma (ayna, dönme, parlaklık, kaydırma, gürültü)
tests/              # GPU ya da veri seti olmadan çalışan hızlı testler
.vscode/            # yorumlayıcı, test ve çalıştırma ayarları
```

## Veri ve lisanslar

- **MVTec AD**: CC BY-NC-SA 4.0, yalnızca ticari olmayan kullanım. Burada yeniden dağıtılmıyor; kod tarafından indiriliyor.
- Veri setleri, çıktılar ve model checkpoint'leri git dışında tutuluyor (`.gitignore`).

## Sınırlamalar

Sonuçlar geldikçe yazılacak (örneğin hangi kusur türlerinin kaçırıldığı, CPU'daki hız, ışığa ve
hizalamaya duyarlılık).
