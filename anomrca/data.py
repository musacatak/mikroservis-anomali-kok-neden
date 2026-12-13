"""RCAEval vakalarını okuma ve ön işleme."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_ROOT = Path("data/raw/rcaeval")


@dataclass
class Case:
    """Tek bir arıza vakası."""

    name: str
    dataset: str          # ör. RE1-OB
    system: str           # ob / ss / tt
    fault: str            # cpu, mem, disk, delay, loss, ...
    root_cause: str       # kök neden servisi
    inject_time: int      # Unix zamanı (s)
    metrics: pd.DataFrame  # index: zaman (s), kolonlar: <servis>_<metrik>

    @property
    def times(self) -> np.ndarray:
        return self.metrics.index.to_numpy()

    @property
    def inject_index(self) -> int:
        """Enjeksiyon anına karşılık gelen ilk satırın konumu."""
        return int(np.searchsorted(self.times, self.inject_time, side="left"))


def service_of(column: str) -> str:
    """`<servis>_<metrik>` kolon adından servis adı.

    RCAEval puanlamasıyla aynı kural: ilk `_`'den önceki kısım, `-db` eki
    katlanır (ör. `carts-db_cpu` -> `carts`).
    """
    return column.split("_", 1)[0].replace("-db", "")


def preprocess(metrics: pd.DataFrame) -> pd.DataFrame:
    """Zamanı index yapar, eksikleri doldurur, sabit kolonları atar."""
    df = metrics.copy()
    if "time" in df.columns:
        df = df.set_index("time")
    df = df.sort_index()
    df = df.apply(pd.to_numeric, errors="coerce").astype(float)
    df = df.ffill().bfill()
    df = df.loc[:, df.nunique(dropna=True) > 1]
    return df


def load_index(root: Path | str = DEFAULT_ROOT) -> pd.DataFrame:
    return pd.read_parquet(Path(root) / "cases.parquet")


def load_case(row, root: Path | str = DEFAULT_ROOT) -> Case:
    """`cases.parquet` satırından (Series veya namedtuple) vakayı yükler."""
    get = (lambda k: row[k]) if isinstance(row, (pd.Series, dict)) else (lambda k: getattr(row, k))
    case_dir = Path(root) / get("case")
    metrics = preprocess(pd.read_parquet(case_dir / "metrics.parquet"))
    inject_time = int(float((case_dir / "inject_time.txt").read_text().strip()))
    return Case(
        name=get("case"),
        dataset=get("dataset"),
        system=get("system"),
        fault=get("fault"),
        root_cause=get("root_cause_service"),
        inject_time=inject_time,
        metrics=metrics,
    )


def iter_cases(datasets: list[str] | None = None, root: Path | str = DEFAULT_ROOT,
               limit: int | None = None):
    """İstenen veri kümelerindeki vakaları sırayla verir."""
    idx = load_index(root)
    if datasets:
        idx = idx[idx["dataset"].isin(datasets)]
    if limit:
        idx = idx.groupby("dataset", group_keys=False).head(limit)
    for _, row in idx.iterrows():
        yield load_case(row, root)
