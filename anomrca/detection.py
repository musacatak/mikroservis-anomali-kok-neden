"""Çevrimiçi anomali (arıza başlangıcı) tespiti.

Kurulum: serinin ilk `train_seconds` saniyesi normal kabul edilen eğitim penceresidir
(enjeksiyon zamanı kullanılmaz). Eğitim penceresi ikiye bölünür: ilk kısımda model
uydurulur, son kısımdaki skorlardan eşik kalibre edilir. Sonra eğitim penceresinden
sonrası taranır; skor eşiği `persistence` ardışık adım boyunca aşarsa ilk alarm verilir.

Her dedektörün varsayılan eşik ayarları yalnızca geliştirme bölümünde (RE1,
repetition == 1) seçilmiştir; bkz. docs/AYARLAMA.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def robust_scale(train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Medyan ve IQR; IQR sıfırsa std, o da sıfırsa 1 kullanılır."""
    med = np.median(train, axis=0)
    iqr = np.subtract(*np.percentile(train, [75, 25], axis=0))
    std = train.std(axis=0)
    scale = np.where(iqr > 0, iqr, np.where(std > 0, std, 1.0))
    return med, scale


def floored_scale(train: np.ndarray, rel_floor: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Medyan ve tabanlı ölçek: max(IQR/1.349, std, rel_floor·|medyan|).

    Eğitimde neredeyse sabit olan metriklerin z-skorlarının patlamasını önler.
    """
    med = np.median(train, axis=0)
    iqr = np.subtract(*np.percentile(train, [75, 25], axis=0))
    scale = np.maximum(np.maximum(iqr / 1.349, train.std(axis=0)), rel_floor * np.abs(med))
    return med, np.where(scale > 0, scale, 1.0)


class Detector:
    """Anomali skoru üreten temel sınıf. Alt sınıflar fit/score yazar.

    `score(X)` her satır için bir skor döndürür ve nedensel olmalıdır: t anındaki
    skor yalnızca X[:t+1]'e bağlı olabilir.

    Sınıf öznitelikleri `detect` için varsayılan eşik ayarlarıdır.
    """

    name = "base"
    smooth = 1          # nedensel hareketli ortalama penceresi (s)
    quantile = 1.0      # kalibrasyon skorlarının yüzdeliği
    margin = 1.0        # eşik çarpanı
    persistence = 5     # alarm için ardışık aşım sayısı

    def fit(self, X: np.ndarray) -> "Detector":
        raise NotImplementedError

    def score(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class RobustZDetector(Detector):
    """Metrik başına tabanlı z-skoru; zaman adımı skoru = k'ıncı en büyük |z|.

    k > 1, tek bir gürültülü metriğin alarm üretmesini engeller (oylama).
    """

    name = "robust_z"
    smooth = 5
    margin = 2.0
    persistence = 5

    def __init__(self, k: int = 3):
        self.k = k

    def fit(self, X):
        self.med_, self.scale_ = floored_scale(X)
        return self

    def score(self, X):
        z = np.abs((X - self.med_) / self.scale_)
        k = min(self.k, z.shape[1])
        return np.partition(z, -k, axis=1)[:, -k]


class IsolationForestDetector(Detector):
    """Sağlam ölçeklenmiş çok değişkenli veri üzerinde Isolation Forest."""

    name = "iforest"
    quantile = 0.99
    persistence = 10

    def __init__(self, n_estimators: int = 200, seed: int = 0, clip: float = 50.0):
        self.n_estimators = n_estimators
        self.seed = seed
        self.clip = clip

    def _transform(self, X):
        return np.clip((X - self.med_) / self.scale_, -self.clip, self.clip)

    def fit(self, X):
        self.med_, self.scale_ = robust_scale(X)
        self.model_ = IsolationForest(n_estimators=self.n_estimators,
                                      random_state=self.seed).fit(self._transform(X))
        return self

    def score(self, X):
        return -self.model_.score_samples(self._transform(X))


from .lstm_ae import LSTMAEDetector  # noqa: E402  (Detector tanımından sonra)

DETECTORS = {cls.name: cls for cls in (RobustZDetector, IsolationForestDetector,
                                       LSTMAEDetector)}


@dataclass
class DetectionResult:
    alarm_time: float | None   # ilk alarmın zamanı (None: alarm yok)
    threshold: float
    scores: pd.Series          # tarama bölgesindeki skorlar (index: zaman)


def first_alarm(flags: np.ndarray, persistence: int) -> int | None:
    """`persistence` ardışık True'nun ilkinin konumu; yoksa None."""
    run = 0
    for i, f in enumerate(flags):
        run = run + 1 if f else 0
        if run >= persistence:
            return i - persistence + 1
    return None


def detect(metrics: pd.DataFrame, detector: Detector, train_seconds: int = 300,
           calib_fraction: float = 1 / 3, quantile: float | None = None,
           margin: float | None = None, persistence: int | None = None,
           smooth: int | None = None) -> DetectionResult:
    """Eğitim penceresinden sonra ilk alarmı arar.

    Eşik = margin × (kalibrasyon skorlarının `quantile` yüzdeliği). None verilen
    ayarlar dedektörün varsayılanından alınır.
    """
    quantile = detector.quantile if quantile is None else quantile
    margin = detector.margin if margin is None else margin
    persistence = detector.persistence if persistence is None else persistence
    smooth = detector.smooth if smooth is None else smooth
    if smooth > 1:
        metrics = metrics.rolling(smooth, min_periods=1).mean()
    X = metrics.to_numpy(dtype=float)
    t = metrics.index.to_numpy()
    n_train = int(np.searchsorted(t, t[0] + train_seconds, side="left"))
    if n_train < 10 or n_train >= len(X):
        raise ValueError("Eğitim penceresi geçersiz")
    n_fit = max(int(n_train * (1 - calib_fraction)), 5)
    detector.fit(X[:n_fit])
    scores = detector.score(X)  # tüm seri: pencereli modeller geçmiş bağlamı kullanır
    threshold = margin * float(np.quantile(scores[n_fit:n_train], quantile))
    scan = scores[n_train:]
    idx = first_alarm(scan > threshold, persistence)
    alarm = None if idx is None else float(t[n_train + idx])
    return DetectionResult(alarm, threshold, pd.Series(scan, index=t[n_train:]))
