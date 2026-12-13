import pandas as pd
import pytest

import networkx as nx
import numpy as np

from anomrca.rca import (RCA_METHODS, BaroNonZeroRCA, BaroRCA, CorrPageRankRCA, NSigmaRCA, PCPageRankRCA,
                         RandomRCA, RCAMethod, _personalized_pagerank, aggregate_by_service,
                         baro_preprocess, baro_windows, split_at)
from tests.conftest import INJECT_STEP, T0


def test_split_at(case):
    normal, anomalous = split_at(case.metrics, case.inject_time)
    assert len(normal) == INJECT_STEP and normal.index.max() < case.inject_time
    with pytest.raises(ValueError):
        split_at(case.metrics, T0 + 3)
    with pytest.raises(ValueError):
        split_at(case.metrics, T0 + 10_000)


def test_baro_preprocess():
    df = pd.DataFrame({"a_mem": [2e6, 4e6], "a_cpu": [1.0, 1.0], "a_latency-50": [1.0, 2.0],
                       "a_latency-90": [1.0, 3.0]})
    out = baro_preprocess(df)
    assert list(out.columns) == ["a_mem", "a_latency-90"]
    assert out["a_mem"].tolist() == [2.0, 4.0]


def test_aggregate_by_service_takes_max():
    s = pd.Series({"a_cpu": 1.0, "a_mem": 5.0, "b_cpu": 3.0, "b-db_cpu": 7.0})
    out = aggregate_by_service(s)
    assert list(out.index) == ["b", "a"] and out["b"] == 7.0


def test_baro_ranks_root_cause_first(case):
    ranking = BaroRCA().rank(case.metrics, case.inject_time)
    assert ranking[0] == "cart"
    assert set(ranking) == {"front", "cart", "pay"}


def test_baro_uses_signed_scores(case):
    m = case.metrics.copy()
    m.loc[m.index >= case.inject_time, "pay_cpu"] -= 1000  # yalnızca düşüş
    scores = BaroRCA().metric_scores(m, case.inject_time)
    assert scores["pay_cpu"] < scores["cart_cpu"]


def test_random_rca_is_reproducible_permutation(case):
    r1 = RandomRCA(seed=1).rank(case.metrics, case.inject_time)
    r2 = RandomRCA(seed=1).rank(case.metrics, case.inject_time)
    assert r1 == r2 and sorted(r1) == ["cart", "front", "pay"]
    rankings = {tuple(RandomRCA(seed=s).rank(case.metrics, 0)) for s in range(20)}
    assert len(rankings) > 1


@pytest.mark.parametrize("name", ["baro", "baro_nz", "nsigma", "corr_pagerank", "pc_pagerank"])
def test_methods_rank_root_cause_first(case, name):
    ranking = RCA_METHODS[name]().rank(case.metrics, case.inject_time)
    assert ranking[0] == "cart"
    assert set(ranking) == {"front", "cart", "pay"}


def test_baro_windows_lengths(case):
    normal, anomalous = baro_windows(case.metrics, case.inject_time, window=100)
    assert len(normal) == 100 and len(anomalous) == 100
    assert list(normal.columns) == list(anomalous.columns)
    assert not any(c.endswith("_latency-50") for c in normal.columns)


def test_baro_nz_drops_zero_iqr_metrics(case):
    m = case.metrics.copy()
    spike = np.zeros(len(m))
    spike[::50] = 10.0                              # normalde seyrek küçük sıçramalar (IQR = 0)
    after = m.index >= case.inject_time             # arızadan sonra ham birimde büyük değerler
    spike[after] = 1e6 * np.random.default_rng(0).random(after.sum())
    m["pay_diskio"] = spike
    assert BaroRCA().rank(m, case.inject_time)[0] == "pay"
    assert BaroNonZeroRCA().rank(m, case.inject_time)[0] == "cart"
    assert "pay_diskio" not in BaroNonZeroRCA().metric_scores(m, case.inject_time)


def test_nsigma_uses_mean_std():
    X = np.array([[0.0, 1.0], [2.0, 1.0]])
    center, scale = NSigmaRCA()._center_scale(X)
    assert center.tolist() == [1.0, 1.0] and scale.tolist() == [1.0, 1.0]


def test_personalized_pagerank_prefers_high_score():
    G = nx.DiGraph()
    G.add_nodes_from(["a", "b", "c"])
    pr = _personalized_pagerank(G, pd.Series({"a": 5.0, "b": -1.0, "c": 1.0}))
    assert pr.idxmax() == "a" and pr["b"] < pr["c"]


def test_pc_causal_graph_reverses_edges():
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    y = 2 * x + rng.normal(scale=0.1, size=500)
    z = 3 * y + rng.normal(scale=0.1, size=500)
    w = rng.normal(size=500)
    G = PCPageRankRCA().causal_graph(pd.DataFrame({"x_a": x, "y_a": y, "z_a": z, "w_a": w}))
    assert set(G.nodes) == {"x_a", "y_a", "z_a", "w_a"}
    assert G.degree("w_a") == 0
    assert G.has_edge("y_a", "x_a") or G.has_edge("x_a", "y_a")
    # v-yapısı: x -> y <- v  yönlü kenar verir, ters grafta y -> x ve y -> v
    v = rng.normal(size=500)
    y2 = x + v + rng.normal(scale=0.1, size=500)
    G2 = PCPageRankRCA().causal_graph(pd.DataFrame({"x_a": x, "v_a": v, "y_a": y2}))
    assert G2.has_edge("y_a", "x_a") and not G2.has_edge("x_a", "y_a")


def test_corr_pagerank_without_edges(case):
    ranking = CorrPageRankRCA(min_corr=1.1).rank(case.metrics, case.inject_time)
    assert ranking[0] == "cart"


def test_registry_and_base():
    assert set(RCA_METHODS) == {"baro", "baro_nz", "nsigma", "corr_pagerank", "pc_pagerank",
                                "random"}
    with pytest.raises(NotImplementedError):
        RCAMethod().rank(pd.DataFrame(), 0)
