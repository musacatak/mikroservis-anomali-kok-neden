import numpy as np
import pandas as pd

from anomrca.data import iter_cases, load_case, load_index, preprocess, service_of
from tests.conftest import INJECT_STEP, T0


def test_service_of_follows_rcaeval_rule():
    assert service_of("adservice_cpu") == "adservice"
    assert service_of("ts-auth-service_latency-90") == "ts-auth-service"
    assert service_of("carts-db_mem") == "carts"


def test_preprocess_sets_index_fills_and_drops_constant():
    df = pd.DataFrame({"time": [3, 1, 2], "a_cpu": [1.0, np.nan, 3.0],
                       "b_cpu": [5.0, 5.0, 5.0], "c_mem": ["1", "2", "x"]})
    out = preprocess(df)
    assert list(out.index) == [1, 2, 3]
    assert "b_cpu" not in out.columns
    assert not out.isna().any().any()
    assert out.loc[1, "a_cpu"] == 3.0  # bfill (ilk satır eksikti)


def test_load_index_and_case(data_root):
    idx = load_index(data_root)
    assert len(idx) == 4
    c = load_case(idx.iloc[0], data_root)
    assert c.inject_time == T0 + INJECT_STEP
    assert c.inject_index == INJECT_STEP
    assert c.times[0] == T0
    assert c.root_cause == "cart"
    assert "front_const" not in c.metrics.columns
    # namedtuple satırı da kabul edilir
    c2 = load_case(next(idx.itertuples()), data_root)
    assert c2.name == c.name


def test_iter_cases_filters(data_root):
    assert len(list(iter_cases(root=data_root))) == 4
    assert len(list(iter_cases(["SYN-A"], root=data_root))) == 2
    assert len(list(iter_cases(root=data_root, limit=1))) == 2
