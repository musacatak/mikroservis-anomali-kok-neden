# Veri Notları: RCAEval

Kaynak: RCAEval benchmark (Pham ve ark., WWW 2025), MIT lisansı.
Hugging Face: `phamquiluan/RCAEval` (Parquet). İndirme: `python scripts/download_data.py`.

## Genel yapı (cases.parquet, 735 vaka)
| Süit | Vaka | Sistemler | Arıza türleri | Kaynaklar |
|---|---|---|---|---|
| RE1 | 375 (125 × OB/SS/TT) | Online Boutique, Sock Shop, Train Ticket | cpu, mem, disk, delay, loss | metrik |
| RE2 | 270 (90 × 3) | aynı | + socket | metrik, log, iz (SS'de iz yok) |
| RE3 | 90 (30 × 3) | aynı | kod düzeyi f1–f5 | metrik, log, iz (SS'de iz yok) |

Her vaka klasörü: `metrics.parquet` + `inject_time.txt` (Unix zaman damgası);
RE2/RE3'te ek olarak log ve iz dosyaları.

## RE1 ayrıntıları (2026-12-04 incelemesi)
- Örnekleme: 1 saniye. Tipik vaka 12 dk (721 adım); OB'nin bir kısmı 70 dk.
- **Enjeksiyon serinin tam ortasında:** ilk yarı normal, ikinci yarı arızalı.
  Anomali tespiti bu yüzden "arıza ne zaman başladı" (değişim noktası) sorusu
  olarak kurulabilir; normal yarı yanlış alarm ölçümü için kullanılır.
- Metrik sayısı: OB 49–59, SS 57–63, TT 198–238.
- Kolon adı `<servis>_<metrik>`; servis adı son `_`'den önceki kısım.
  Metrik türleri: `cpu`, `mem`, `load`/`workload`, `latency` / `latency-50` / `latency-90`, `error`.
- Her sistemde 5 kök neden servisi × 5 arıza türü × 5 tekrar.
- Eksik değer oranı < %1; vaka başına 3–10 sabit kolon (atılmalı).

## Keşif amaçlı ön kontrol (resmi sonuç değildir)
Bilinen enjeksiyon zamanıyla, BARO benzeri sağlam z-skor (medyan/IQR, normal
yarıya göre; servis skoru = metriklerinin en büyüğü) ile hızlı bir sıralama:

| | AC@1 | AC@3 |
|---|---|---|
| RE1-OB | 0.72 | 0.88 |
| RE1-SS | 0.84 | 0.98 |
| RE1-TT | 0.53 | 0.80 |

En zor durumlar: TT'de `delay` (AC@1 0.28) ve tüm sistemlerde `loss`.
Bu sayılar yalnızca verinin beklendiği gibi davrandığını doğrulamak içindir;
raporda kullanılacak sonuçlar `results/` altındaki deney çıktılarından gelecek.

## RE2 ayrıntıları (2026-12-04 incelemesi)
- Yalnızca metrikler indirildi (114 MB); log (372 MB) ve iz (2.5 GB) kullanılmıyor.
- 270 vaka = 3 sistem × 6 arıza (cpu, mem, disk, delay, loss, socket) × 5 servis × 3 tekrar.
  Geliştirme: tekrar 1 (90), test: tekrar 2–3 (180).
- Tipik vaka 24 dk (1441 adım), enjeksiyon yine ortada (720 normal adım).
- Metrik sayısı: OB 69–77, SS 74–82, TT 340–376. RE1'e ek türler: `diskio`, `socket`.
- `diskio` metrikleri normalde çoğunlukla 0 (IQR = 0) ve ham birimde; bkz. AYARLAMA.md, BARO-NZ.
