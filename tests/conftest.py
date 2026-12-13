import numpy as np
import pandas as pd
import pytest

from anomrca.data import Case, preprocess

SERVICES = ["front", "cart", "pay", "cart-db"]
T0, N, INJECT_STEP = 1_700_000_000, 721, 360


def make_metrics(root: str = "cart", shift: float = 15.0, seed: int = 0,
                 n: int = N, inject_step: int = INJECT_STEP) -> pd.DataFrame:
    """Gürültülü sentetik metrikler; arıza kök neden servisinin cpu, bellek ve
    gecikmelerinde basamak yaratır, gecikme ön servise (front) yayılır."""
    rng = np.random.default_rng(seed)
    data = {"time": T0 + np.arange(n)}
    for s in SERVICES:
        data[f"{s}_cpu"] = 10 + rng.normal(0, 1, n)
        data[f"{s}_mem"] = 2e8 + rng.normal(0, 1e6, n)
        data[f"{s}_latency-90"] = 50 + rng.normal(0, 2, n)
        data[f"{s}_latency-50"] = 20 + rng.normal(0, 1, n)
    data["front_const"] = np.ones(n)
    df = pd.DataFrame(data)
    df.loc[inject_step:, f"{root}_cpu"] += shift
    df.loc[inject_step:, f"{root}_mem"] += 1e6 * shift
    df.loc[inject_step:, f"{root}_latency-90"] += 4 * shift
    df.loc[inject_step:, f"{root}_latency-50"] += 2 * shift
    df.loc[inject_step:, "front_latency-90"] += shift
    return df


@pytest.fixture
def raw_metrics():
    return make_metrics()


@pytest.fixture
def case(raw_metrics):
    return Case(name="syn_cart_cpu_1", dataset="SYN-A", system="syn", fault="cpu",
                root_cause="cart", inject_time=T0 + INJECT_STEP,
                metrics=preprocess(raw_metrics))


@pytest.fixture
def data_root(tmp_path):
    """RCAEval düzeninde küçük bir sentetik veri kökü (2 veri kümesi × 2 tekrar)."""
    rows = []
    for ds in ["SYN-A", "SYN-B"]:
        for rep, root in [(1, "cart"), (2, "pay")]:
            name = f"{ds.lower()}_{root}_cpu_{rep}"
            d = tmp_path / name
            d.mkdir()
            make_metrics(root=root, seed=rep).to_parquet(d / "metrics.parquet")
            (d / "inject_time.txt").write_text(str(T0 + INJECT_STEP))
            rows.append(dict(case=name, dataset=ds, suite="SYN", system="syn",
                             root_cause_service=root, fault="cpu", repetition=rep))
    pd.DataFrame(rows).to_parquet(tmp_path / "cases.parquet")
    return tmp_path
