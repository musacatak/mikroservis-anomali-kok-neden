"""Tek komutla deney: python run_experiments.py [--datasets RE1-OB RE1-SS RE1-TT]

Çıktılar results/<etiket>/ altına yazılır:
  detection.csv  vaka × dedektör ilk alarm ve sınıfı
  rca.csv        vaka × RCA yöntemi × ayar (oracle kaydırmaları ve uçtan uca) sırası
  summary.md     özet tablolar (AC@1 için %95 bootstrap GA)
  config.json    kullanılan ayarlar
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from anomrca.data import DEFAULT_ROOT, load_case, load_index
from anomrca.experiment import DEV_REPETITION, Config, run_case, summarize_detection, summarize_rca


def _init_worker():
    import torch
    torch.set_num_threads(1)  # süreç başına tek iş parçacığı (aşırı abonelik olmasın)


def _work(args):
    row, root, cfg = args
    return run_case(load_case(row, root), cfg)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", default=["RE1-OB", "RE1-SS", "RE1-TT"])
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--split", choices=["test", "dev", "all"], default="test",
                   help="dev: repetition 1 (ayar seçimi), test: diğer tekrarlar")
    p.add_argument("--limit", type=int, default=None, help="veri kümesi başına vaka sınırı")
    p.add_argument("--out", default=None, help="çıktı klasörü (varsayılan results/<zaman>)")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)

    cfg = Config()
    idx = load_index(args.root)
    idx = idx[idx["dataset"].isin(args.datasets)]
    if args.split != "all":
        idx = idx[(idx["repetition"] == DEV_REPETITION) == (args.split == "dev")]
    if args.limit:
        idx = idx.groupby("dataset", group_keys=False).head(args.limit)
    out = Path(args.out or f"results/{time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)

    jobs = [(row, args.root, cfg) for _, row in idx.iterrows()]
    t0 = time.time()
    det_rows, rca_rows = [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        for d, r in ex.map(_work, jobs, chunksize=4):
            det_rows += d
            rca_rows += r
    det, rca = pd.DataFrame(det_rows), pd.DataFrame(rca_rows)
    det.to_csv(out / "detection.csv", index=False)
    rca.to_csv(out / "rca.csv", index=False)
    (out / "config.json").write_text(json.dumps(
        {**asdict(cfg), "datasets": args.datasets, "split": args.split, "n_cases": len(idx),
         "runtime_s": round(time.time() - t0, 1)}, indent=2))

    sd, sr = summarize_detection(det), summarize_rca(rca)
    with open(out / "summary.md", "w", encoding="utf-8") as f:
        f.write(f"# Deney özeti ({len(idx)} vaka, bölüm: {args.split})\n\n## Anomali tespiti (ilk alarm)\n\n")
        f.write(sd.to_markdown() + "\n\n## Kök neden analizi\n\n")
        f.write(sr.to_markdown(index=False) + "\n")
    print(f"{len(idx)} vaka, {time.time() - t0:.0f} s -> {out}")
    return out


if __name__ == "__main__":
    main()
