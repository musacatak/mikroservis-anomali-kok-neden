"""Rapor şekillerini bir deney klasöründen üretir.

Kullanım: python scripts/make_figures.py results/re1_test_v3
Çıktı:    <klasör>/figures/*.pdf ve *.png (IEEE tek sütun genişliği, 3.5 in)

Şekil 1  gecikme_egrisi   AC@1 - RCA'ya verilen zamanın gerçek enjeksiyondan kayması
Şekil 2  isi_haritasi     AC@1: RCA yöntemi x zaman kaynağı (oracle / dedektörler)
Şekil 3  tespit_sonuclari İlk alarm sınıfları: dedektör x veri kümesi
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anomrca.evaluation import bootstrap_ci  # noqa: E402

# Doğrulanmış varsayılan paletin ilk dört kategorik yuvası (sabit sıra).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
MARKERS = ["o", "s", "^", "D", "v"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]

RCA_LABELS = {"baro": "BARO", "corr_pagerank": "Korelasyon-PageRank",
              "pc_pagerank": "PC-PageRank", "nsigma": "n-sigma", "baro_nz": "BARO-NZ"}
DET_LABELS = {"robust_z": "Robust z", "lstm_ae": "LSTM-AE", "iforest": "Isolation Forest"}
SYSTEM_LABELS = {"OB": "Online Boutique", "SS": "Sock Shop", "TT": "Train Ticket"}


def ds_label(ds: str) -> str:
    """'RE2-OB' -> 'Online Boutique' (bilinmeyen adlar olduğu gibi)."""
    return SYSTEM_LABELS.get(ds.split("-")[-1], ds)
OUTCOMES = [("on_time", "Zamanında (≤60 s)"), ("late", "Geç"),
            ("early", "Erken (yanlış alarm)"), ("missed", "Kaçırıldı")]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": TEXT2,
    "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)


def offset_curve(rca: pd.DataFrame, out: Path):
    x = rca[rca["setting"].str.startswith("offset")].copy()
    x["hit"] = (x["rank"] <= 1).astype(float)
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.axvline(0, color=TEXT2, linewidth=0.6, linestyle=":")
    ax.text(2, 0.98, "gerçek enjeksiyon", color=TEXT2, fontsize=6.5, va="top")
    rows = []
    for i, (m, label) in enumerate(RCA_LABELS.items()):
        g = x[x["rca"] == m].groupby("offset")["hit"]
        offs = np.array(sorted(g.groups))
        stats = np.array([bootstrap_ci(g.get_group(o).to_numpy(), n_boot=2000) for o in offs])
        ax.fill_between(offs, stats[:, 1], stats[:, 2], color=SERIES[i], alpha=0.12,
                        linewidth=0)
        ax.plot(offs, stats[:, 0], color=SERIES[i], linewidth=1.5, marker=MARKERS[i],
                markersize=4, markeredgecolor="white", markeredgewidth=0.6, label=label)
        rows += [{"rca": label, "offset_s": o, "AC@1": s[0], "lo": s[1], "hi": s[2]}
                 for o, s in zip(offs, stats)]
    rnd = x[x["rca"] == "random"]["hit"].mean()
    ax.axhline(rnd, color=TEXT2, linewidth=0.8, linestyle="--")
    ax.text(-62, rnd + 0.02, "rastgele", color=TEXT2, fontsize=6.5, ha="left")
    ax.set_xlabel("RCA'ya verilen zamanın kayması (s)  [− erken, + geç]")
    ax.set_ylabel("AC@1")
    ax.set_ylim(0, 1)
    ax.set_xticks(sorted(x["offset"].unique()))
    ax.legend(frameon=False, loc="upper center", handlelength=1.8, ncol=3,
              bbox_to_anchor=(0.5, -0.22), columnspacing=1.0)
    save(fig, out, "sekil1_gecikme_egrisi")
    pd.DataFrame(rows).round(3).to_csv(out / "sekil1_veri.csv", index=False)


def heatmap(rca: pd.DataFrame, out: Path):
    cols = [("offset+0", "Oracle"), ("e2e_robust_z", "Robust z"),
            ("e2e_lstm_ae", "LSTM-AE"), ("e2e_iforest", "IForest")]
    x = rca.copy()
    x["hit"] = (x["rank"] <= 1).astype(float)
    M = (x.pivot_table(index="rca", columns="setting", values="hit")
         .loc[list(RCA_LABELS), [c for c, _ in cols]])
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    ax.imshow(M.to_numpy(), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(M.to_numpy()):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                color="white" if v > 0.55 else TEXT)
    ax.set_xticks(range(len(cols)), [lab for _, lab in cols])
    ax.set_yticks(range(len(M)), [RCA_LABELS[m] for m in M.index])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-.5, len(M)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel("Anomali zamanının kaynağı")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    save(fig, out, "sekil2_isi_haritasi")
    M.set_axis([lab for _, lab in cols], axis=1).round(3).to_csv(out / "sekil2_veri.csv")


def detection_bars(det: pd.DataFrame, out: Path):
    share = (det.groupby(["dataset", "detector"])["outcome"].value_counts(normalize=True)
             .unstack(fill_value=0.0))
    datasets, dets = sorted(det["dataset"].unique()), list(DET_LABELS)
    fig, axes = plt.subplots(1, len(datasets), figsize=(7.16, 1.6), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, ds in zip(axes, datasets):
        left = np.zeros(len(dets))
        for k, (o, _) in enumerate(OUTCOMES):
            vals = np.array([share.loc[(ds, d)].get(o, 0.0) for d in dets])
            ax.barh(range(len(dets)), vals, left=left, color=SERIES[k], height=0.62,
                    edgecolor="white", linewidth=1.0)
            for y, (lft, v) in enumerate(zip(left, vals)):
                if v >= 0.12:
                    ax.text(lft + 0.015, y, f"{v:.2f}", va="center", fontsize=6.5,
                            color="white" if k == 0 else TEXT)
            left += vals
        ax.set_title(ds_label(ds), color=TEXT)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.invert_yaxis()
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(dets)), [DET_LABELS[d] for d in dets])
    axes[len(axes) // 2].set_xlabel("Vaka oranı")
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[k]) for k in range(len(OUTCOMES))]
    fig.legend(handles, [lab for _, lab in OUTCOMES], loc="lower center", ncol=4,
               frameon=False, bbox_to_anchor=(0.5, -0.34))
    save(fig, out, "sekil3_tespit_sonuclari")
    share.round(3).to_csv(out / "sekil3_veri.csv")


def main(run_dir: str):
    run = Path(run_dir)
    rca, det = pd.read_csv(run / "rca.csv"), pd.read_csv(run / "detection.csv")
    out = run / "figures"
    offset_curve(rca, out)
    heatmap(rca, out)
    detection_bars(det, out)
    print(f"Şekiller -> {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/re1_test_v3")
