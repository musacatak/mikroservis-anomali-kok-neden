"""Değerlendirme ölçütleri ve istatistiksel testler."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy import stats

MISSING_RANK = np.inf  # kök neden listede yoksa ya da RCA çalışamadıysa


def rank_of(ranking: Sequence[str] | None, root_cause: str) -> float:
    """Kök nedenin 1'den başlayan sırası; yoksa sonsuz."""
    if not ranking or root_cause not in ranking:
        return MISSING_RANK
    return float(list(ranking).index(root_cause) + 1)


def ac_at_k(ranks: Sequence[float], k: int) -> float:
    """AC@k: kök nedenin ilk k içinde olduğu vaka oranı."""
    r = np.asarray(ranks, dtype=float)
    return float(np.mean(r <= k)) if len(r) else float("nan")


def avg_at_k(ranks: Sequence[float], k: int = 5) -> float:
    """Avg@k: AC@1 ... AC@k ortalaması."""
    return float(np.mean([ac_at_k(ranks, j) for j in range(1, k + 1)]))


def detection_outcome(alarm_time: float | None, inject_time: float,
                      tolerance: float = 60.0) -> str:
    """İlk alarmı sınıflandırır: early / on_time / late / missed."""
    if alarm_time is None:
        return "missed"
    if alarm_time < inject_time:
        return "early"
    return "on_time" if alarm_time - inject_time <= tolerance else "late"


def bootstrap_ci(values: Sequence[float], stat: Callable = np.mean, n_boot: int = 10000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Yüzdelik bootstrap güven aralığı: (istatistik, alt, üst)."""
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boots = np.array([stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(stat(x)), float(lo), float(hi)


def mcnemar_exact(hits_a: Sequence[bool], hits_b: Sequence[bool]) -> float:
    """Eşleştirilmiş ikili sonuçlar (ör. AC@1 isabeti) için kesin McNemar p-değeri."""
    a, b = np.asarray(hits_a, bool), np.asarray(hits_b, bool)
    only_a, only_b = int(np.sum(a & ~b)), int(np.sum(~a & b))
    if only_a + only_b == 0:
        return 1.0
    return float(stats.binomtest(only_a, only_a + only_b, 0.5).pvalue)


def wilcoxon_paired(x: Sequence[float], y: Sequence[float]) -> float:
    """Eşleştirilmiş Wilcoxon işaretli sıra testi p-değeri (farklar sıfırsa 1)."""
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[np.isfinite(d) & (d != 0)]
    if len(d) == 0:
        return 1.0
    return float(stats.wilcoxon(d).pvalue)
