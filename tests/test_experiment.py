import json
import math

import pandas as pd

import run_experiments
from anomrca.experiment import Config, run_case, safe_rank, summarize_detection, summarize_rca
from anomrca.rca import BaroRCA


def test_safe_rank_handles_missing_and_invalid(case):
    assert math.isinf(safe_rank(BaroRCA(), case.metrics, None, "cart"))
    assert math.isinf(safe_rank(BaroRCA(), case.metrics, case.times[2], "cart"))
    assert safe_rank(BaroRCA(), case.metrics, case.inject_time, "cart") == 1


def test_run_case_rows(case):
    cfg = Config(detectors=["robust_z"], offsets=[0, 60])
    assert cfg.rca_methods == ["baro", "baro_nz", "nsigma", "corr_pagerank", "pc_pagerank",
                               "random"]
    det, rca = run_case(case, cfg)
    assert len(det) == 1 and det[0]["outcome"] == "on_time"
    settings = {(r["rca"], r["setting"]) for r in rca}
    assert ("baro", "offset+0") in settings and ("random", "e2e_robust_z") in settings
    assert len(rca) == 6 * (2 + 1)
    baro_e2e = next(r for r in rca if r["rca"] == "baro" and r["setting"] == "e2e_robust_z")
    assert baro_e2e["rank"] == 1 and baro_e2e["offset"] >= 0


def test_summaries():
    det = pd.DataFrame({"dataset": ["A"] * 3, "detector": ["d"] * 3,
                        "outcome": ["on_time", "missed", "early"], "delay": [10, None, -5]})
    sd = summarize_detection(det)
    assert sd.loc[("A", "d"), "late"] == 0.0
    assert sd.loc[("A", "d"), "median_delay_s"] == 10
    rca = pd.DataFrame({"dataset": ["A"] * 4, "rca": ["m"] * 4, "setting": ["s"] * 4,
                        "rank": [1, 2, 4, float("inf")]})
    sr = summarize_rca(rca, n_boot=100).iloc[0]
    assert sr["AC@1"] == 0.25 and sr["AC@3"] == 0.5 and sr["n"] == 4


def test_main_end_to_end(data_root, tmp_path):
    out = run_experiments.main(["--datasets", "SYN-A", "SYN-B", "--root", str(data_root),
                                "--split", "test", "--workers", "1",
                                "--out", str(tmp_path / "res")])
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["n_cases"] == 2 and cfg["split"] == "test"
    det = pd.read_csv(out / "detection.csv")
    assert set(det["case"]) == {"syn-a_pay_cpu_2", "syn-b_pay_cpu_2"}
    assert "Kök neden analizi" in (out / "summary.md").read_text(encoding="utf-8")
    dev = run_experiments.main(["--datasets", "SYN-A", "--root", str(data_root), "--split",
                                "dev", "--limit", "1", "--workers", "1",
                                "--out", str(tmp_path / "dev")])
    assert json.loads((dev / "config.json").read_text())["n_cases"] == 1
