# Literatür Özeti

Son güncelleme: 2026-12-04.
Künyeler yayın sayfalarından (arXiv, ACM, IEEE, yayınevi, proje sayfaları) doğrulandı;
✓ işaretsiz olanlar alanın standart temel kaynaklarıdır.

## 1. Genel çerçeve ve benchmark

| Anahtar | Çalışma | Not |
|---|---|---|
| `soldani2022survey` ✓ | Soldani & Brogi, *Anomaly Detection and Failure Root Cause Analysis in (Micro)Service-Based Cloud Applications: A Survey*, ACM Computing Surveys 55(3), 2022 | Alanın standart taraması; AD ve RCA tekniklerini veri türüne (metrik/log/iz) göre sınıflar. Giriş bölümü için temel kaynak. |
| `pham2025rcaeval` ✓ | Pham ve ark., *RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems with Telemetry Data*, WWW Companion 2025 | **Kullandığımız veri kümesi.** 735 vaka (RE1/RE2/RE3), 3 sistem, 11 arıza türü, 15 taban çizgisi. Servis ve gösterge düzeyinde değerlendirme. |
| `pham2024howfar` ✓ | Pham, Ha & Zhang, *Root Cause Analysis for Microservice System based on Causal Inference: How Far Are We?*, ASE 2024 | 9 nedensel keşif ve 21 RCA yöntemini karşılaştırır: tek bir en iyi yöntem yok; nedensel keşif büyük graflarda ve kenar yönlerinde zorlanıyor; metrik sayısı arttıkça süre hızla artıyor. **PC-PageRank'in bizde BARO'nun gerisinde kalmasıyla uyumlu.** |

## 2. Anomali tespiti (çok değişkenli zaman serisi)

| Anahtar | Çalışma | Not |
|---|---|---|
| `liu2008iforest` | Liu, Ting & Zhou, *Isolation Forest*, ICDM 2008 | Kullandığımız IForest dedektörü. Bizim gözlemimiz: ağaçlar yalnızca eğitim aralığında bölündüğü için birkaç metrikteki büyük kaymaya duyarsız. |
| `malhotra2016lstm` ✓ | Malhotra ve ark., *LSTM-based Encoder-Decoder for Multi-sensor Anomaly Detection*, ICML 2016 Anomaly Detection Workshop (arXiv:1607.00148) | EncDec-AD: yalnızca normal veriyle eğitilen LSTM otokodlayıcı, yeniden kurma hatası. **LSTM-AE dedektörümüzün temeli.** |
| `su2019omni` ✓ | Su ve ark., *Robust Anomaly Detection for Multivariate Time Series through Stochastic Recurrent Neural Network* (OmniAnomaly), KDD 2019 | GRU + VAE, yeniden kurma olasılığı; SMD veri kümesini tanıttı. Derin AD için ana referans. |
| `audibert2020usad` ✓ | Audibert ve ark., *USAD: UnSupervised Anomaly Detection on Multivariate Time Series*, KDD 2020 | Çekişmeli eğitilen otokodlayıcılar; hızlı ve kararlı. Derin AD için ikinci referans. |
| `kim2022rigorous` ✓ | Kim ve ark., *Towards a Rigorous Evaluation of Time-Series Anomaly Detection*, AAAI 2022 | Point-adjust protokolü başarımı şişirir; rastgele skor bile en iyi yöntem gibi görünebilir. PA olmadan derin yöntemler basit taban çizgilerini çoğu zaman anlamlı biçimde geçemiyor. **Neden PA kullanmadığımızın ve LSTM-AE'nin robust z'yi geçememesinin bağlamı.** |

## 3. Kök neden analizi (metrik tabanlı)

| Anahtar | Çalışma | Not |
|---|---|---|
| `wu2020microrca` ✓ | Wu, Tordsson, Elmroth & Kao, *MicroRCA: Root Cause Localization of Performance Issues in Microservices*, IEEE/IFIP NOMS 2020 | Servis + makine öznitelikli grafı, anormal alt graf, kişiselleştirilmiş PageRank. **corr_pagerank yöntemimizin esin kaynağı** (RE1'de topoloji olmadığından graf korelasyondan kuruluyor). |
| `meng2020microcause` ✓ | Meng ve ark., *Localizing Failure Root Causes in a Microservice through Causality Inference* (MicroCause), IWQoS 2020 | PC tabanlı zaman serisi nedensel graf (PCTS) + zamansal nedene yönelik rastgele yürüyüş. **pc_pagerank yönteminin ailesi.** |
| `ikram2022rcd` ✓ | Ikram ve ark., *Root Cause Analysis of Failures in Microservices through Causal Discovery* (RCD), NeurIPS 2022 | Arızayı kök nedene müdahale olarak görür; yalnızca kök nedenle ilgili graf parçasını öğrenir. Tam PC'nin çok metrikle uygulanamaz olduğunu vurgular (bizim top-20 sınırlamamızın gerekçesi). |
| `li2022circa` ✓ | Li ve ark., *Causal Inference-Based Root Cause Analysis for Online Service Systems with Intervention Recognition* (CIRCA), KDD 2022 | RCA'yı müdahale tanıma olarak kurar; regresyon tabanlı hipotez testi, mimari bilgisinden graf. |
| `pham2024baro` ✓ | Pham, Ha & Zhang, *BARO: Robust Root Cause Analysis for Microservices via Multivariate Bayesian Online Change Point Detection*, FSE 2024 | Çok değişkenli Bayesçi çevrimiçi değişim noktası tespiti + RobustScorer (medyan/IQR). **Doğrudan ilgili:** RCA yöntemlerinin doğru anomali tespitini varsaydığını, hatalı tespitin RCA'yı bozduğunu belirtir ve RobustScorer'ı tespit hatasına duyarsız olacak şekilde tasarlar. **Kullandığımız BARO RCA'sı bu çalışmanın RobustScorer'ıdır.** |

## 4. Çok kaynaklı ve uçtan uca yaklaşımlar

| Anahtar | Çalışma | Not |
|---|---|---|
| `lee2023eadro` ✓ | Lee ve ark., *Eadro: An End-to-End Troubleshooting Framework for Microservices on Multi-source Data*, ICSE 2023 | AD ve kök neden yerelleştirmeyi metrik + log + iz ile tek modelde birleştirir. Uçtan uca bakışın derin öğrenme karşılığı. |
| `yu2023nezha` ✓ | Yu ve ark., *Nezha: Interpretable Fine-Grained Root Causes Analysis for Microservices on Multi-modal Observability Data*, ESEC/FSE 2023 | Arızasız ve arızalı dönemlerdeki olay örüntülerini karşılaştırır; kod bölgesi ve kaynak türü düzeyinde açıklanabilir kök neden. |

## 5. LLM tabanlı RCA

| Anahtar | Çalışma | Not |
|---|---|---|
| `chen2024rcacopilot` ✓ | Chen ve ark., *Automatic Root Cause Analysis via Large Language Models for Cloud Incidents* (RCACopilot), EuroSys 2024 | Microsoft olaylarında tanı verisi toplama + LLM ile kök neden kategorisi ve açıklama; doğruluk 0.766'ya kadar. |
| `xu2025openrca` ✓ | Xu ve ark., *OpenRCA: Can Large Language Models Locate the Root Cause of Software Failures?*, ICLR 2025 | 335 arıza, 68 GB telemetri. En iyi ajan kurgusu bile yaklaşık %11 tam doğru; LLM'lerin ham telemetriden RCA'da henüz zayıf olduğunu gösterir. İsteğe bağlı LLM deneyimiz için bağlam. |

## 6. Yöntem temelleri

| Anahtar | Çalışma |
|---|---|
| `spirtes2000causation` | Spirtes, Glymour & Scheines, *Causation, Prediction, and Search*, 2. baskı, MIT Press, 2000 (PC algoritması) |
| `page1999pagerank` | Page, Brin, Motwani & Winograd, *The PageRank Citation Ranking: Bringing Order to the Web*, Stanford InfoLab, 1999 |

## Projenin konumu

**Literatürde iyi bilinenler:**
- RCA yöntemlerinin çoğu arıza zamanını bilinen (oracle) kabul eder.
- BARO bu varsayımın zayıflığını açıkça belirtir ve RCA bileşenini tespit hatasına dayanıklı tasarlar.
- Nedensel yöntemlerin metrik tabanlı benchmarklarda basit istatistiksel yöntemleri her zaman geçemediği gösterilmiştir (Pham ve ark., ASE 2024).

**Bu projenin eklediği:** Aynı benchmark ve aynı test bölümü üzerinde 3 dedektör × 4 RCA
yöntemini uçtan uca ölçen sistematik bir değerlendirme. Somut olarak:
1. RCA doğruluğunun kontrollü zaman kaymasına göre eğrisi (−60…+180 s).
2. Tespit sonucu sınıflarına (erken/zamanında/geç/kaçırılan) göre RCA kaybının ayrıştırılması.
3. Ortalama/std (n-sigma) ile medyan/IQR (BARO) arasındaki tek farkın, gecikmeli tespitte
   belirleyici olduğunun nicel kanıtı: 30 s gecikmede normal pencerenin std'si medyan
   8.5×, IQR'ı 1.07× büyüyor; n-sigma AC@1 0.58 → 0.16, BARO 0.71 → 0.73.

Bu, BARO'nun tasarım gerekçesinin bağımsız ve nicel bir doğrulaması ve graf/nedensel
yöntemlere genişletilmesidir. Yeni bir algoritma iddiası değildir.

## İlgili Çalışmalar bölümü için taslak paragraf

> Mikroservislerde anomali tespiti ve kök neden analizi üzerine kapsamlı bir tarama
> Soldani ve Brogi [soldani2022survey] tarafından sunulmuştur. Çok değişkenli zaman serisi
> anomali tespitinde LSTM tabanlı otokodlayıcılar [malhotra2016lstm], stokastik
> tekrarlayan ağlar [su2019omni] ve çekişmeli otokodlayıcılar [audibert2020usad] öne
> çıkmaktadır; ancak Kim ve ark. [kim2022rigorous], yaygın point-adjust protokolünün
> başarımı şişirdiğini ve bu protokol olmadan derin yöntemlerin basit taban çizgilerini
> çoğunlukla geçemediğini göstermiştir. Metrik tabanlı kök neden analizinde graf
> üzerinde rastgele yürüyüş [wu2020microrca], PC tabanlı nedensel keşif
> [meng2020microcause, ikram2022rcd] ve müdahale tanıma [li2022circa] yaklaşımları
> önerilmiştir. Pham ve ark. [pham2024howfar], nedensel yöntemlerin gerçekçi
> benchmarklarda tutarlı üstünlük sağlamadığını raporlamıştır. Eadro [lee2023eadro] ve
> Nezha [yu2023nezha] çok kaynaklı veriyle tespit ve yerelleştirmeyi birleştirir; son
> olarak büyük dil modelleriyle RCA [chen2024rcacopilot, xu2025openrca] umut verici
> ancak henüz sınırlı başarımdadır. Çalışmamıza en yakın olan BARO [pham2024baro],
> anomali tespitinin hatalarına dayanıklı bir RCA bileşeni önermektedir. Biz bu
> dayanıklılığı RCAEval [pham2025rcaeval] üzerinde birden çok dedektör ve RCA yöntemiyle
> uçtan uca ve nicel olarak inceliyoruz.
