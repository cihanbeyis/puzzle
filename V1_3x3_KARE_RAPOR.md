# Puzzlebot V1 - 3x3 Kare Raporu

## Surum Kimligi

- Surum adi: `3x3_kare`
- Git tag: `3x3_kare`
- Alternatif tag: `v1-3x3_kare`
- Son yerel commit: `7d5a345 Restore 3x3 board grid on startup`
- Ana test run: `data/image2_3x3_square_seed000010`
- Puzzle tipi: 3x3 kare gorsel puzzle
- Girinti-cikinti: yok

## V1'in Amaci

Bu surumde hedef, jigsaw zorlugu eklemeden once en temel parca/container davranisini oturtmaktir.
Robot cozum stratejisi bu asamada bilerek geri plana alindi. Once parcanin sahne, cozum tahtasi,
grid hucreleri ve buffer alanlari arasinda nasil hareket edecegi netlestirildi.

## Temel Mimari Kararlari

- Her parca ayri bir `QGraphicsItem` olarak ele alinir.
- Parca, sadece goruntu dosyasi degil; icinde cizilebilir parca item'i tasiyan bir container mantigiyla dusunulur.
- Sahne, parcalari serbest pozisyonda tutan bir container'dir.
- Cozum tahtasi, grid hucrelerinden olusan bir board container'dir.
- Her board hucresi en fazla 1 parca alabilir.
- Buffer alani 2 gecici slot icerir.
- Her buffer slotu en fazla 1 parca alabilir.
- Parca kopyalanmaz; sahne, board ve buffer arasinda tekil nesne olarak tasinir.

## UI Davranislari

- Parca sahne icinde mouse ile secilebilir.
- Secili parca sahne icinde serbestce hareket ettirilebilir.
- Parca cozum tahtasindaki istenen grid hucresine tasinabilir.
- Board hucresi doluysa yeni parca otomatik olarak uzerine konmaz.
- Dolu hucreye birakilan parca eski yerine geri doner.
- Board hucresindeki parca tekrar secilip baska hucreye veya buffera tasinabilir.
- Buffer slotu doluysa yeni parca otomatik swap yapmaz.
- Buffer'a konan parca buffer'dan tekrar alinabilir.

## Buffer Davranisi

- Buffer parcanin olcusune uyar.
- Parca buffer'in olcusune zorla resize edilmez.
- Birinci buffer slotu parcanin boyutuna gore buyur veya kuculur.
- Ikinci buffer slotu, birinci buffer slotunun yeni yuksekligine gore asagi kayar.
- Buffer sahipligi pozisyona bagli degildir; parcanin hangi buffer slotunda oldugu ayri takip edilir.
- Bu sayede buffer slotu yer degistirse bile icindeki parca kaybolmaz.

## Rotasyon Davranisi

- Secili parca `d` tusu ile 90 derecelik dilimler halinde dondurulebilir.
- Mevcut desteklenen rotasyonlar: `0`, `90`, `180`, `270`.
- Bu davranis gelecekte 360 derece serbest aciya genisletilebilecek sekilde ayri tutulmustur.
- Buffer'daki parca dondurulunce buffer olcusu parcanin yeni durusuna gore tekrar hesaplanir.
- Board hucresindeki parca dondurulunce hucresindeki rotasyon bilgisi guncellenir.

## Baslangic Durumu Duzeltmesi

V1 sonunda kritik bir hata duzeltildi:

- Uygulama ilk acildiginda `mode`, `rows`, `cols` sadece trace'in ilk event'i calistiktan sonra doluyordu.
- Bu yuzden ilk ekranda baslik yanlis olarak `Asama 0: Numarali Kareler` gorunebiliyor ve board grid cizilmeyebiliyordu.
- Duzeltme: `TraceState`, artik ilk olusurken `puzzle.json` icinden `mode`, `rows`, `cols` degerlerini okuyor.
- Sonuc: Uygulama acilir acilmaz 3x3 board grid dogru gorunuyor.

## Kullanici Tuslari

- Mouse: parcayi sec ve surukle
- `d`: secili parcayi 90 derece dondur
- `r`: yeniden baslat
- `space`, sag ok, `k`: ileri
- sol ok, `j`: geri
- `w/s`: log yukari/asagi
- `a`: otomatik oynatma
- `q`: cik

## Dogrulama

Calistirilan kontroller:

```powershell
python -m py_compile match.py viz.py
```

Sonuc:

- `match.py` derleme kontrolu basarili.
- `viz.py` derleme kontrolu basarili.

Buffer olcu testi:

- Normal durus: buffer ve parca ayni olcuye geldi.
- 90 derece durus: buffer ve parca yeni donmus olcuyle ayni hale geldi.

Baslangic grid testi:

- `TraceState` ilk acilista `square_image_grid`, `3`, `3` bilgilerini dogru okudu.
- Board grid geometrisi uretildi.

## V1 Kapsamina Bilerek Alinmayanlar

- Robotun nihai cozum stratejisi bu surumde ele alinmadi.
- Girinti-cikintili jigsaw parcalar bu surumun ana hedefi degildir.
- 360 derece serbest rotasyon henuz yoktur.
- Parca yerlestirme robot mantigi henuz nihai degildir.
- Kaynak gorsel kullanmadan gercek puzzle cozum stratejisi henuz bu surumun konusu degildir.

## Sonraki Mantikli Adimlar

- Manuel UI davranislari icin otomatik test mekanizmasi eklemek.
- Sahne -> board, board -> board, board -> buffer, buffer -> board akislarini test etmek.
- Dolu hucre ve dolu buffer reddetme davranisini test etmek.
- 90 derece rotasyonu test etmek.
- Daha sonra 360 derece serbest rotasyon icin `QGraphicsItem` transform tabanli model kurmak.
- 3x3 kare davranisi sabitlendikten sonra 4x4/5x5 kare ve sonra jigsaw sekle geri donmek.
