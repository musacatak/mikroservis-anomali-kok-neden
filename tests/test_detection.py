import numpy as np
import pytest

from anomrca.detection import (DETECTORS, Detector, IsolationForestDetector, RobustZDetector,
                                detect, first_alarm, floored_scale, robust_scale)
from anomrca.data import preprocess
from tests.conftest import INJECT_STEP, T0, make_metrics


def test_robust_scale_falls_back_for_constant_columns():
    X = np.array([[1.0, 5.0, 2.0], [2.0, 5.0, 2.0], [3.0, 5.0, 2.0], [4.0, 5.0, 2.0],
                  [100.0, 5.0, 2.0]])
    med, scale = robust_scale(X)
    assert med[0] == 3.0 and scale[0] == 2.0
    assert scale[1] == 1.0  # IQR ve std sıfır


def test_robust_scale_uses_std_when_iqr_zero():
    X = np.array([[0.0], [0.0], [0.0], [0.0], [0.0], [10.0]])
    _, scale = robust_scale(X)
    assert scale[0] == pytest.approx(X.std())


def test_floored_scale_has_relative_floor():
    X = np.full((20, 2), 1e6)
    X[0, 1] = 0.0
    med, scale = floored_scale(X)
    assert scale[0] == pytest.approx(1e3)  # 1e-3 × |medyan|
    assert scale[1] >= X[:, 1].std()
    _, zero_scale = floored_scale(np.zeros((5, 1)))
    assert zero_scale[0] == 1.0


def test_first_alarm():
    flags = np.array([1, 0, 1, 1, 0, 1, 1, 1, 1], bool)
    assert first_alarm(flags, 1) == 0
    assert first_alarm(flags, 2) == 2
    assert first_alarm(flags, 3) == 5
    assert first_alarm(flags, 5) is None


@pytest.mark.parametrize("name", list(DETECTORS))
def test_detectors_find_step_change(name):
    m = preprocess(make_metrics(shift=30))
    res = detect(m, DETECTORS[name]())
    assert res.alarm_time is not None
    assert T0 + INJECT_STEP <= res.alarm_time <= T0 + INJECT_STEP + 60
    assert len(res.scores) == len(m) - 300


def test_detect_overrides_and_invalid_window():
    m = preprocess(make_metrics(shift=30))
    res = detect(m, RobustZDetector(k=1), quantile=0.5, margin=1.0, persistence=1, smooth=1)
    assert res.alarm_time is not None
    with pytest.raises(ValueError):
        detect(m, RobustZDetector(), train_seconds=5)
    with pytest.raises(ValueError):
        detect(m, RobustZDetector(), train_seconds=10_000)


def test_k_is_capped_by_metric_count():
    det = RobustZDetector(k=10).fit(np.random.default_rng(0).normal(size=(50, 3)))
    assert det.score(np.zeros((4, 3))).shape == (4,)


def test_iforest_scores_outliers_higher():
    rng = np.random.default_rng(0)
    det = IsolationForestDetector(n_estimators=50).fit(rng.normal(size=(200, 4)))
    s = det.score(np.vstack([np.zeros(4), np.full(4, 20.0)]))
    assert s[1] > s[0]


def test_lstm_windows_are_causal():
    from anomrca.lstm_ae import windows
    X = np.arange(10, dtype=float).reshape(5, 2)
    W = windows(X, 3)
    assert W.shape == (5, 3, 2)
    assert W[0].tolist() == [[0, 1]] * 3          # başta ilk satır tekrarlanır
    assert W[4].tolist() == X[2:5].tolist()        # t=4 penceresi X[2..4]


def test_lstm_ae_is_deterministic():
    from anomrca.lstm_ae import LSTMAEDetector
    X = np.random.default_rng(0).normal(size=(80, 3))
    s1 = LSTMAEDetector(epochs=3).fit(X).score(X)
    s2 = LSTMAEDetector(epochs=3).fit(X).score(X)
    assert s1.shape == (80,) and np.allclose(s1, s2)


def test_base_detector_is_abstract():
    with pytest.raises(NotImplementedError):
        Detector().fit(np.zeros((2, 2)))
    with pytest.raises(NotImplementedError):
        Detector().score(np.zeros((2, 2)))
