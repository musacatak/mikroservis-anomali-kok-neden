# Mikroservis Mimarilerinde ML Tabanlı Anomali Tespiti ve Kök Neden Analizi

Ankara Üniversitesi Bilgisayar Mühendisliği — Yapay Zeka dersi (lisansüstü) dönem projesi.
Veri: [docs/VERI.md](docs/VERI.md) · Ayar seçimi: [docs/AYARLAMA.md](docs/AYARLAMA.md)

## Kurulum ve çalıştırma
```bash
py -3.14 -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/download_data.py re1 re2  # yalnızca metrikler, ~230 MB
.venv/Scripts/python run_experiments.py --out results/re1_test_v3   # ~3 dk
.venv/Scripts/python run_experiments.py --datasets RE2-OB RE2-SS RE2-TT --out results/re2_test_v2
.venv/Scripts/python scripts/make_figures.py results/re1_test_v3   # şekiller -> results/.../figures
.venv/Scripts/python -m pytest                          # birim testler + kapsama (≥ %85)
```

## Yapı
- `anomrca/data.py` — RCAEval vakalarını okuma ve ön işleme
- `anomrca/detection.py` — çevrimiçi anomali tespiti (robust z, Isolation Forest)
- `anomrca/lstm_ae.py` — LSTM otokodlayıcı dedektörü (PyTorch, CPU)
- `anomrca/rca.py` — kök neden analizi (BARO, BARO-NZ, n-sigma, korelasyon-PageRank, PC-PageRank, rastgele)
- `anomrca/evaluation.py` — AC@k, Avg@k, tespit sınıfları, bootstrap GA, McNemar, Wilcoxon
- `anomrca/experiment.py`, `run_experiments.py` — uçtan uca deney (tek komut)
- `docs/LITERATUR.md` — literatür özeti
- `results/` — deney çıktıları; raporlanan sayılar yalnızca buradan alınır
