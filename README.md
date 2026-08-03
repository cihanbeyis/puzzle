# puzzlebot — Aşama 0

Puzzle çözen robot projesinin görü katmanı. Bu aşamada **hiç donanım yok**:
sentetik veriyle segmentasyon ve kenar analizini doğruluyoruz.

## Kurulum

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

VS Code'da `Python: Select Interpreter` ile `.venv`'i seç.

## Çalıştırma

```bash
# 1) Sentetik puzzle üret (24 parça, gerçek tab/blank geometrisiyle)
python -m puzzlebot.synth --rows 4 --cols 6 --out data/run01

# 2) Sahneyi analiz et
python -m puzzlebot.segment --scene data/run01/scene.png --out data/run01
```

Kendi görselinle: `--image benim_resmim.jpg`

### Üretilen dosyalar

| Dosya | İçerik |
|---|---|
| `source.png` | Kesilmeden önceki kaynak görsel |
| `scene.png` | Parçalar döndürülüp masaya dağıtılmış hali — **boru hattının girdisi** |
| `pieces/*.png` | Her parça ayrı, alfa kanallı |
| `truth.json` | Ground truth: gerçek grid konumu, dönüş açısı, kenar tipleri |
| `mask.png` | Segmentasyon maskesi — ilk bakılacak hata ayıklama çıktısı |
| `overlay.png` | Kenarlar renkli, köşeler işaretli görsel doğrulama |
| `pieces.json` | Eşleştirme aşamasının girdisi |

`overlay.png` renk kodu: **kırmızı** = çıkıntı (tab), **turuncu** = girinti (blank),
**yeşil** = düz kenar. Beyaz noktalar tespit edilen köşeler.

## Mevcut durum

4×6 sentetik puzzle, 4 farklı seed üzerinde ölçüldü:

- Segmentasyon: **24/24 parça**, köşe tespiti hiç başarısız olmuyor
- Kenar sınıflandırma: 96 kenarda **1-4 hatalı** (yaklaşık %96-98 doğruluk)

Kalan hataların tamamı köşe tespitinden geliyor: köşe kontur üzerinde birkaç
piksel kayınca düz kenar komşusunun eğrisinden pay alıyor ve tab/blank
görünüyor. **İyileştirilecek ilk yer burası.**

`find_corners` içindeki not önemli: aşındırma (erosion) tabanlı "cekirdek kare"
yaklaşımını denedim, hatayı 2'den 6'ya çıkardı. Sezgiye güvenme, `truth.json`
karşısında ölç.

## Sonraki adım — Aşama 0.5: eşleştirme

`pieces.json` hazır. Yazılacak `match.py`:

1. Her kenar çifti için uyumluluk: tab ancak blank'e oturur, düz kenar hiçbir
   şeye oturmaz — bu tek kural arama uzayının çoğunu siler
2. Şekil skoru: kenar A ile kenar B'nin ayna görüntüsü arasındaki ortalama
   nokta mesafesi (her kenar zaten 64 noktaya normalize edilmiş)
3. Renk skoru: `edge_colors_lab` dizileri arasında Lab uzayında mesafe
4. Birleştirme: en iyi skordan başlayarak union-find, her adımda geometrik
   tutarlılık kontrolü
5. Doğrulama: `truth.json`'daki `row`/`col` ile karşılaştır

## Yol haritası

- [x] **Aşama 0** — sentetik veri + segmentasyon + kenar analizi
- [ ] **Aşama 0.5** — eşleştirme ve çözücü, 24 parçada %100
- [ ] **Aşama 1** — gantry + vakum, elle verilen koordinatlarda al-koy
- [ ] **Aşama 2** — kamera→makine kalibrasyonu (ArUco homografisi)
- [ ] **Aşama 3** — kapalı döngü: gerçek fotoğraf → çöz → diz
- [ ] **Aşama 4** — 100 parça, hız ve güvenilirlik

## Gerçek kameraya geçerken

`segment_scene` zemin rengini görüntünün kenar şeridinden tahmin ediyor.
Gerçek düzenekte:

- Zemin **mat** ve parçalardan uzak renkte olsun (koyu mavi/yeşil)
- Işık difüz ve tepeden; gölge doğrudan kenar geometrisini bozar
- Eşik değerlerini (`dh > 12`, `ds > 55`, `dv > 55`) kendi düzeneğinde kalibre et
- `min_area`'yı kendi piksel/mm oranına göre ayarla
