# Ayar Seçimi Günlüğü

**Kural:** Hiperparametreler yalnızca geliştirme bölümünde (RE1, `repetition == 1`,
75 vaka) seçilir. Raporlanan sonuçlar test bölümünden (`repetition 2–5`, 300 vaka)
gelir: `python run_experiments.py` (varsayılan `--split test`).

## Anomali tespiti (2026-12-04)
Ortak kurulum: ilk 300 s eğitim (ilk 2/3 uydurma, son 1/3 eşik kalibrasyonu),
ilk alarm = eşiğin `persistence` ardışık saniye aşılması. Sınıflar: early (enjeksiyondan
önce), on_time (≤ 60 s), late (> 60 s), missed.

| Deneme (geliştirme bölümü) | on_time | early | missed |
|---|---|---|---|
| robust_z, IQR ölçeği, en büyük \|z\|, z ≤ 1000 kırpma | 0.43 | 0.21 | 0.32 |
| aynı, kırpmasız | 0.47 | 0.36 | 0.09 |
| iforest, q = 0.99, persistence = 10 (seçilen) | 0.47 | 0.16 | 0.11 |
| robust_z, tabanlı ölçek, 5 s yumuşatma, k = 3, margin 2 (seçilen) | 0.71 | 0.21 | 0.03 |

Bulgular:
- Neredeyse sabit metriklerde IQR ≈ 0 olduğu için z-skorlar patlıyor, kalibre edilen
  eşik kırpma sınırına dayanıyor ve alarm hiç tetiklenmiyordu (`missed` %32). Çözüm:
  ölçek = max(IQR/1.349, std, 10⁻³·|medyan|).
- Tek metriğin aşması yerine en az k = 3 metriğin aşması yanlış alarmları azaltıyor
  (TT'de 200+ metrik var; çoklu karşılaştırma etkisi).
- Seçilen ayarın komşuları (margin 1.5–3, k 3–5, yumuşatma 1–5) 0.59–0.68 arasında;
  sonuç tek bir noktaya aşırı uydurulmuş değil.
- Isolation Forest, eğitim aralığının dışına çıkan değerleri sınırdaki noktalarla aynı
  yaprağa koyduğundan, az sayıda metrikteki büyük kaymaya duyarsız; sentetik
  testlerde de görüldü.
- Not: Normal bölümde taranan süre sistemden sisteme değişiyor (SS 60 s, TT 180 s,
  OB'nin bir kısmı 1800 s); `early` oranları sistemler arasında doğrudan
  karşılaştırılmamalı.

### LSTM otokodlayıcı (2026-12-04)
Mimari sabit (ayar yapılmadı): pencere 20 s, LSTM gizli boyut 32, 40 epoch tam yığın
Adam (lr 0.01), tohum 0. Izgara: yumuşatma {1, 5} × k {1, 3, 5} × q {0.99, 1.0} ×
margin {1, 1.5, 2, 3} × persistence {5, 10}.

| Seçilen (geliştirme bölümü) | on_time | early | missed |
|---|---|---|---|
| yumuşatma 1, k = 5, q = 0.99, margin 1.5, persistence 10 | 0.61 | 0.15 | 0.15 |

İlk 15 ayar 0.56–0.61 arasında.

## Kök neden analizi
Kök neden yöntemlerinde ayar seçimi yapılmadı; varsayılanlar literatürden/RCAEval'den.

- **BARO** RCAEval uygulamasına birebir uyduruldu: işaretli maksimum, IQR = 0 → ölçek 1,
  bellek MB, `latency-50` atılır, enjeksiyonun iki yanında 600 satır, servis = ilk `_`
  öncesi, `-db` katlanır.
- **n-sigma**: aynı ön işleme, ortalama/std ile z-skor.
- **corr_pagerank** (MicroRCA tarzı, topolojisiz): servis temsilcisi = en anormal metrik,
  kenar = anomali penceresinde |korelasyon| ≥ 0.3, kişiselleştirilmiş PageRank (α = 0.85),
  skor = PageRank × anomali skoru.
- **pc_pagerank**: BARO skoru en yüksek 20 metrik, 5 adımda bir örnekleme, PC (Fisher-z,
  α = 0.05, stable), kenarlar ters çevrilir, kişiselleştirilmiş PageRank.

### BARO-NZ (2026-12-04, RE2 eklenirken)
**Nasıl ortaya çıktı (açıklık için):** RE2 test koşusunda orijinal BARO'nun bilinen
zamanla bile AC@1 0.22'de kaldığı görüldü. Tanı ve varyant seçimi bundan sonra
**yalnızca geliştirme bölümlerinde** (RE1 + RE2, `repetition == 1`, 165 vaka) yapıldı:
RE2 geliştirme vakalarının 51/90'ında en yüksek skorlu metrik `diskio`; bunların 47'sinde
o metriğin normal penceredeki IQR'ı 0 (normalde hep ~0, arada küçük sıçramalar). Orijinal BARO
bu durumda ölçeği 1 aldığı için bayt cinsinden ham sıçrama (ör. skor 41 719)
sıralamayı ele geçiriyor. RCAEval'in `baro` uygulaması RE2'de de aynı ön işlemeyi
kullanıyor (diskio/socket'e özel işlem yok); README yalnızca RE2-TT için BARO sonucu
veriyor (Avg@5 ≈ 0.8). Bizim orijinal BARO'muzun RE2-TT Avg@5'i 0.75: uygulama doğru,
sorun yöntemin IQR = 0 kuralında.

| IQR = 0 durumunda (geliştirme, AC@1) | RE1-OB | RE1-SS | RE1-TT | RE2-OB | RE2-SS | RE2-TT | ort. |
|---|---|---|---|---|---|---|---|
| ölçek 1 (orijinal BARO) | 0.72 | 0.88 | 0.44 | 0.17 | 0.10 | 0.37 | 0.42 |
| ölçek = std | 0.56 | 0.88 | 0.44 | 0.73 | 0.80 | 0.17 | 0.59 |
| **metrik atılır (seçilen: BARO-NZ)** | 0.72 | 0.88 | 0.44 | 0.77 | 0.80 | 0.37 | **0.66** |

- BARO-NZ RE1'de orijinal BARO ile her test vakası ve ayarda aynı AC@1'i ve aynı Avg@5'i (0.885) veriyor; 3000 sıralamanın 103'ü yalnızca alt sıralarda farklı (ilk 3'te 1, ilk 5'te 2 fark).
- Orijinal BARO, sadakat karşılaştırması için deneyde tutuluyor.
- Korelasyon-PageRank ve PC-PageRank aday/kişiselleştirme skorlarını artık BARO-NZ'den
  alıyor (aynı `diskio` sorununu miras almasınlar diye). RE1'de etkisi ihmal edilebilir:
  AC@1 0.586 → 0.585 ve 0.463 → 0.462 (değişen sıralar alt sıralarda).
- Dedektörlerde RE2 için yeniden ayar yapılmadı (RE1 geliştirme ayarları aynen
  kullanıldı); RE2 tespit sonuçları bu yüzden dağılım dışı genelleme ölçüsüdür.
