"""Deney akışı: her vaka için AD → RCA (oracle ve uçtan uca) ve kaydırma taraması."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import Case
from .detection import DETECTORS, detect
from .evaluation import MISSING_RANK, ac_at_k, avg_at_k, bootstrap_ci, detection_outcome, rank_of
from .rca import RCA_METHODS


DEV_REPETITION = 1  # ayar seçimi yalnızca bu tekrarda yapılır; kalanı test


@dataclass
class Config:
    detectors: list[str] = field(default_factory=lambda: list(DETECTORS))
    rca_methods: list[str] = field(default_factory=lambda: list(RCA_METHODS))
    train_seconds: int = 300
    tolerance: float = 60.0
    offsets: list[int] = field(default_factory=lambda: [-60, -30, 0, 30, 60, 120, 180])
    seed: int = 0


def safe_rank(method, metrics, anomaly_time, root_cause) -> float:
    if anomaly_time is None:
        return MISSING_RANK
    try:
        return rank_of(method.rank(metrics, anomaly_time), root_cause)
    except ValueError:
        return MISSING_RANK


def run_case(case: Case, cfg: Config) -> tuple[list[dict], list[dict]]:
    """Bir vaka için tespit satırları ve RCA satırları üretir."""
    base = dict(case=case.name, dataset=case.dataset, fault=case.fault,
                root_cause=case.root_cause)
    det_rows, rca_rows = [], []
    alarms: dict[str, float | None] = {}
    for d in cfg.detectors:
        res = detect(case.metrics, DETECTORS[d](), train_seconds=cfg.train_seconds)
        alarms[d] = res.alarm_time
        delay = None if res.alarm_time is None else res.alarm_time - case.inject_time
        det_rows.append({**base, "detector": d, "alarm_time": res.alarm_time,
                         "delay": delay, "threshold": res.threshold,
                         "outcome": detection_outcome(res.alarm_time, case.inject_time,
                                                      cfg.tolerance)})
    for m in cfg.rca_methods:
        def method():
            return RCA_METHODS[m](seed=cfg.seed) if m == "random" else RCA_METHODS[m]()
        for off in cfg.offsets:
            rca_rows.append({**base, "rca": m, "setting": f"offset{off:+d}", "offset": off,
                             "rank": safe_rank(method(), case.metrics,
                                               case.inject_time + off, case.root_cause)})
        for d, t in alarms.items():
            rca_rows.append({**base, "rca": m, "setting": f"e2e_{d}",
                             "offset": None if t is None else t - case.inject_time,
                             "rank": safe_rank(method(), case.metrics, t, case.root_cause)})
    return det_rows, rca_rows


def summarize_detection(det: pd.DataFrame) -> pd.DataFrame:
    g = det.groupby(["dataset", "detector"])
    out = g["outcome"].value_counts(normalize=True).unstack(fill_value=0.0)
    for col in ["early", "on_time", "late", "missed"]:
        if col not in out:
            out[col] = 0.0
    out = out[["early", "on_time", "late", "missed"]]
    out["median_delay_s"] = g.apply(lambda x: x.loc[x["delay"] >= 0, "delay"].median())
    out["n"] = g.size()
    return out.round(3)


def summarize_rca(rca: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    rows = []
    for (ds, m, s), x in rca.groupby(["dataset", "rca", "setting"]):
        r = x["rank"].to_numpy(float)
        ac1, lo, hi = bootstrap_ci((r <= 1).astype(float), n_boot=n_boot)
        rows.append({"dataset": ds, "rca": m, "setting": s, "n": len(r),
                     "AC@1": ac1, "AC@1_lo": lo, "AC@1_hi": hi,
                     "AC@3": ac_at_k(r, 3), "Avg@5": avg_at_k(r, 5)})
    return pd.DataFrame(rows).round(3)

