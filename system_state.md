# Puzzlebot System State

Bu dosya yeni oturumda kaldigimiz yerden devam etmek icin yazildi.

## Kullanici hedefi

Kullanici puzzle cozen robotun goru/cozum katmanini adim adim gelistiriyor. Nihai hedef gercek jigsaw puzzle'a gitmek, ama su an basamak basamak ilerleniyor.

Kullanici ozellikle sunlari istiyor:
- Cozum sureci canli ve adim adim ekranda izlenebilsin.
- Cozucu `truth.json` veya kaynak resmi kullanarak hile yapmasin.
- `truth.json` sadece `scripts/eval.py` tarafinda olcum icin kullanilsin.
- Gorsellestirme cozum sonucunu degistirmesin.
- Loglar sade Turkce olsun.
- Ekran tek pencere olsun; surekli yeni pencere acilmasin.
- `w/s` log yukari-asagi olarak kalsin.
- Sepetleme animasyonu `g` tusuyla baslasin.

## Mevcut asama

Asama 1 civarindayiz:
- 5x5 gorsel puzzle.
- Parcalar artik sadece kare/dikdortgen degil; girinti-cikintili jigsaw parcalari.
- Kullanilan ana kaynak gorsel: `assets/2.jpg`.
- Ana run dizini: `data/image2_5x5_jigsaw_seed000010`.

Bu run icin:
- `synth.py` 5x5 girinti-cikintili puzzle uretti.
- `segment.py` 25 parcayi buldu.
- `match.py` 25 parcayi tek kumede cozdü.
- Degerlendirme: `25/25 dogru (%100.0)`.
- Trace: `6577 olay`.

Kontrol komutlari:

```powershell
python match.py --out data\image2_5x5_jigsaw_seed000010 --color-weight 0.0 --candidate-top-n 8
python scripts\eval.py data\image2_5x5_jigsaw_seed000010
python viz.py data\image2_5x5_jigsaw_seed000010 --from 1
```

Oynatici tuslari:
- `g`: parcalari sepetlere ayirma animasyonu
- `space` / sag ok / `k`: ileri
- sol ok / `j`: geri
- `w/s` veya yukari/asagi: log yukari-asagi
- `a`: otomatik oynatma
- `+/-`: hiz
- `q`: cikis

## Onemli dosyalar

- `synth.py`: 5x5 girinti-cikintili puzzle uretimi. `make_seam / build_seams` ile ortak dikis tek kez uretiliyor ve iki komsuya paylastiriliyor.
- `segment.py`: sahneden parcayi buluyor, kenar tiplerini ve kenar verilerini `pieces.json` icine yaziyor.
- `match.py`: jigsaw cozucu. `pieces.json` ve `scene.png` kullanir, `truth.json` kullanmaz.
- `viz.py`: `trace.jsonl` oynatici. Cozucuden ayridir.
- `scripts/eval.py`: `truth.json` ile olcum yapar.
- `match_image_grid.py`: daha onceki kaynak-gizli kare/dikdortgen gorsel puzzle cozum denemesi.

## Son yapilan degisiklikler

### `match.py`

`solver_started` trace olayina artik su alanlar yaziliyor:
- `mode`
- `rows`
- `cols`

Boylece viz ekrani 5x5 run'da `0/9` gibi yanlis varsayim gostermiyor, `0/25` gosteriyor.

`pieces_grouped` olayi zaten var:
- parcalari `corners`, `borders`, `inners` sepetlerine ayiriyor.
- `counts`, `expected_counts`, `warnings`, `by_counts`, `by_pattern`, `pieces` alanlarini yaziyor.

Mevcut ana run'da segmentasyonun sepet sonucu:
- bulunan: 4 kose, 11 kenar, 10 ic
- beklenen: 4 kose, 12 kenar, 9 ic
- sebep: bir gercek kenar parcasi segmentasyon tarafinda ic parca gibi algilandi.
- Buna ragmen cozum `25/25`.

### `viz.py`

Sepetleme gorseli eklendi:
- `pieces_grouped` olayina gelince sahne otomatik sepetlere gecmez.
- Kullanici `g` basarsa parcalar tek tek secilir ve ilgili sepete tasinir.
- `w/s` log kaydirma olarak korunur.
- `--live` modunda da `g` ile sepetleme animasyonu calisir.
- `--export` modunda klavye olmadigi icin sepetleme animasyonu videoya otomatik yazilir.

Eklenen/degisen fonksiyonlar:
- `basket_section_layout`
- `render_basket_panel`
- `render_raw_scene_panel`
- `basket_start_xy`
- `basket_sort_frames`
- `blit_clipped`

Gorsel hata duzeltmesi:
- Cozum tahtasinda gecici negatif koordinatlar panel disina tasinca OpenCV kopyalama hatasi veriyordu.
- `blit_clipped` ile panel disi cizim kirpiliyor.

## Dikkat edilmesi gerekenler

- Solver tarafinda `truth.json` okunmamali.
- `puzzle.json` teknik metadata icindir: rows, cols, mode gibi bilgiler okunabilir.
- `truth.json` sadece eval/diagnostic icindir.
- Kullanici "kaynak resmi gizli" derken solver'in orijinal tam gorseli kullanmamasini kastediyor.
- Kullanici gercekci cozum akisi istiyor:
  1. parcalari sahneden bul
  2. cozum baslayinca parcalari sepetle
  3. once koseler
  4. sonra kenarlar
  5. sonra ic parcalar
  6. her adimi ekranda izle

## Bilinen sorunlar / sonraki muhtemel is

Sepetleme su anda sadece trace olayindan gelen sonuclari canlandiriyor. Siradaki mantikli adim:
- cozucu stratejisini gercekten sepet sirasina gore yapmak:
  1. kose parcalariyla basla
  2. kenar hattini kur
  3. ic parcalara gec
- Her sepet karari icin ayri olay yazmak:
  - `basket_piece_selected`
  - `basket_piece_analyzed`
  - `basket_piece_placed`
- Boylece ekranda "bu parcayi neden kose/kenar/ic sepetine koydu" daha anlasilir olur.

Mevcut `pieces_grouped` sadece toplu olay oldugu icin viz animasyonu onu parca parca oynatiyor, ama trace'te her parca icin ayri sepet karari yok.

## Yeni oturum icin onerilen baslangic promptu

```text
Bu repo C:\PYTHON_PROJECTS\puzzlebot. Önce system_state.md dosyasını oku ve oradaki durumdan devam et.

Şu an 5x5 girinti-çıkıntılı görsel puzzle aşamasındayız. Ana run:
data\image2_5x5_jigsaw_seed000010

Öncelik: sepetleme adımını gerçek çözücü akışına daha iyi bağlamak.
İstediğim:
1. Çözüm başlarken tek toplu pieces_grouped yerine, her parça için ayrı sepetleme olayları yazılsın.
2. Viz ekranında g tuşuna basınca parça sahneden seçilsin, kenarları incelensin, neden köşe/kenar/iç olduğu basit Türkçe yazılsın, sonra sepete taşınsın.
3. w/s log yukarı-aşağı olarak kalsın.
4. Solver truth.json kullanmasın; eval.py dışında truth yok.
5. Değişiklikten sonra:
   python -m py_compile match.py viz.py
   python match.py --out data\image2_5x5_jigsaw_seed000010 --color-weight 0.0 --candidate-top-n 8
   python scripts\eval.py data\image2_5x5_jigsaw_seed000010
   komutlarını çalıştır ve sonucu söyle.
```

