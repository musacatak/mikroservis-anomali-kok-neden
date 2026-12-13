"""Kök neden analizi: verilen anomali zamanına göre servisleri sıralar."""
from __future__ import annotations

import zlib

import networkx as nx
import numpy as np
import pandas as pd

from .data import service_of


class RCAMethod:
    name = "base"

    def rank(self, metrics: pd.DataFrame, anomaly_time: float) -> list[str]:
        """Servisleri şüphe sırasına göre (en şüpheli önce) döndürür."""
        raise NotImplementedError


def split_at(metrics: pd.DataFrame, anomaly_time: float, min_rows: int = 10):
    normal = metrics[metrics.index < anomaly_time]
    anomalous = metrics[metrics.index >= anomaly_time]
    if len(normal) < min_rows or len(anomalous) < 1:
        raise ValueError("Anomali zamanı normal/anomali bölümü bırakmıyor")
    return normal, anomalous


def aggregate_by_service(metric_scores: pd.Series) -> pd.Series:
    """Metrik skorlarından servis skoru (en büyük), azalan sırada."""
    svc = metric_scores.groupby(service_of).max()
    return svc.sort_values(ascending=False, kind="stable")


def baro_preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """RCAEval ön işlemesi: latency-50 atılır, sabit kolonlar atılır, bellek MB'ye."""
    df = df.loc[:, [c for c in df.columns if not c.endswith("_latency-50")]]
    df = df.loc[:, (df != df.iloc[0]).any()]
    mem = [c for c in df.columns if c.endswith("_mem")]
    df = df.copy()
    df[mem] = df[mem] / 1e6
    return df


def baro_windows(metrics: pd.DataFrame, anomaly_time: float, window: int = 600):
    """RCAEval tarzı normal/anomali pencereleri (ayrı ön işlenmiş, ortak kolonlar)."""
    normal, anomalous = split_at(metrics, anomaly_time)
    normal = baro_preprocess(normal.tail(window))
    anomalous = baro_preprocess(anomalous.head(window))
    cols = [c for c in normal.columns if c in anomalous.columns]
    return normal[cols], anomalous[cols]


class BaroRCA(RCAMethod):
    """BARO'daki sağlam z-skor sıralaması (Pham ve ark., FSE 2024).

    RCAEval uygulamasını izler (RCAEval/e2e/baro.py, main.py): anomali zamanının
    iki yanında `window` satır; her bölüm ayrı ön işlenir ve ortak kolonlar
    kullanılır; metrik skoru = max((x - medyan) / IQR) (işaretli), IQR = 0 ise
    ölçek 1 (sklearn RobustScaler). Servis skoru metriklerinin en büyüğüdür.
    """

    name = "baro"

    def __init__(self, window: int = 600):
        self.window = window

    def _center_scale(self, X: np.ndarray):
        med = np.median(X, axis=0)
        iqr = np.subtract(*np.percentile(X, [75, 25], axis=0))
        return med, np.where(iqr > 0, iqr, 1.0)

    def metric_scores(self, metrics, anomaly_time):
        normal, anomalous = baro_windows(metrics, anomaly_time, self.window)
        center, scale = self._center_scale(normal.to_numpy())
        z = ((anomalous.to_numpy() - center) / scale).max(axis=0)
        return pd.Series(z, index=normal.columns).dropna()

    def rank(self, metrics, anomaly_time):
        return list(aggregate_by_service(self.metric_scores(metrics, anomaly_time)).index)


class BaroNonZeroRCA(BaroRCA):
    """BARO, ancak normal penceresinde IQR = 0 olan metrikler atılır.

    Orijinal BARO'da IQR = 0 iken ölçek 1 alınır; normalde hep 0 olup arada sıçrayan
    ham birimli metrikler (RE2'deki `diskio`, bayt) bu yüzden sıralamaya hâkim olur.
    Varyant yalnızca geliştirme bölümlerinde seçildi (docs/AYARLAMA.md).
    """

    name = "baro_nz"

    def _center_scale(self, X):
        center, _ = super()._center_scale(X)
        iqr = np.subtract(*np.percentile(X, [75, 25], axis=0))
        return center, np.where(iqr > 0, iqr, np.nan)


class NSigmaRCA(BaroRCA):
    """N-sigma taban çizgisi (RCAEval `nsigma`): ortalama/std ile z-skor, std = 0 ise 1."""

    name = "nsigma"

    def _center_scale(self, X):
        std = X.std(axis=0)
        return X.mean(axis=0), np.where(std > 0, std, 1.0)


def _personalized_pagerank(G: nx.DiGraph, scores: pd.Series, alpha: float = 0.85) -> pd.Series:
    """Düğüm skorlarıyla kişiselleştirilmiş PageRank (negatif skorlar 0'a kırpılır)."""
    pers = scores.clip(lower=0) + 1e-6
    pr = nx.pagerank(G, alpha=alpha, personalization=pers.to_dict(), weight="weight")
    return pd.Series(pr)


class CorrPageRankRCA(RCAMethod):
    """MicroRCA tarzı (Wu ve ark., NOMS 2020) servis grafı üzerinde rastgele yürüyüş.

    RE1'de çağrı topolojisi olmadığından graf veriden kurulur: her servis, en
    anormal (BARO skoru en yüksek) metriğiyle temsil edilir; servisler arası kenar
    ağırlığı anomali penceresindeki |Pearson korelasyonu|. Kişiselleştirme =
    BARO-NZ servis skoru. Skor = PageRank × anomali skoru (MicroRCA'daki gibi).
    """

    name = "corr_pagerank"

    def __init__(self, window: int = 600, alpha: float = 0.85, min_corr: float = 0.3):
        self.window, self.alpha, self.min_corr = window, alpha, min_corr

    def rank(self, metrics, anomaly_time):
        mscores = BaroNonZeroRCA(self.window).metric_scores(metrics, anomaly_time)
        _, anomalous = baro_windows(metrics, anomaly_time, self.window)
        rep = mscores.groupby(service_of).idxmax()          # servis -> temsilci metrik
        svc_score = mscores[rep.values].set_axis(rep.index)
        A = anomalous[rep.values].set_axis(rep.index, axis=1)
        corr = A.corr().abs().fillna(0.0)
        G = nx.DiGraph()
        G.add_nodes_from(rep.index)
        for a in rep.index:
            for b in rep.index:
                if a != b and corr.loc[a, b] >= self.min_corr:
                    G.add_edge(a, b, weight=float(corr.loc[a, b]))
        pr = _personalized_pagerank(G, svc_score, self.alpha)
        final = pr * svc_score.clip(lower=0)
        return list(final.sort_values(ascending=False, kind="stable").index)


class PCPageRankRCA(RCAMethod):
    """PC nedensel grafı + kişiselleştirilmiş PageRank (RCAEval `pc_pagerank` ailesi).

    PC çok değişkende yavaş olduğundan BARO-NZ skoru en yüksek `top_n` metrikle
    sınırlanır ve seri `downsample` adımda bir örneklenir. Kenarlar etkiden nedene
    doğru ters çevrilir; yürüyüş anomaliyi geriye, kök nedene taşır.
    """

    name = "pc_pagerank"

    def __init__(self, window: int = 600, top_n: int = 20, downsample: int = 5,
                 alpha_ci: float = 0.05, alpha: float = 0.85):
        self.window, self.top_n, self.downsample = window, top_n, downsample
        self.alpha_ci, self.alpha = alpha_ci, alpha

    def causal_graph(self, data: pd.DataFrame) -> nx.DiGraph:
        """PC iskeleti; i -> j kenarı ters grafa j -> i olarak eklenir."""
        from causallearn.search.ConstraintBased.PC import pc

        X = data.to_numpy()
        X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)
        X = X + np.random.default_rng(0).normal(0, 1e-6, X.shape)  # tekil matrisi önler
        cg = pc(X, alpha=self.alpha_ci, indep_test="fisherz", stable=True,
                show_progress=False, verbose=False)
        M = cg.G.graph
        names = list(data.columns)
        G = nx.DiGraph()
        G.add_nodes_from(names)
        for i in range(len(names)):
            for j in range(len(names)):
                if M[j, i] == 1 and M[i, j] == -1:      # i -> j
                    G.add_edge(names[j], names[i], weight=1.0)
                elif M[i, j] == -1 and M[j, i] == -1:   # i - j (yönsüz)
                    G.add_edge(names[i], names[j], weight=1.0)
        return G

    def rank(self, metrics, anomaly_time):
        mscores = BaroNonZeroRCA(self.window).metric_scores(metrics, anomaly_time)
        top = mscores.sort_values(ascending=False).index[: self.top_n]
        normal, anomalous = baro_windows(metrics, anomaly_time, self.window)
        data = pd.concat([normal, anomalous])[top].iloc[:: self.downsample]
        data = data.loc[:, data.std() > 0]
        G = self.causal_graph(data)
        pr = _personalized_pagerank(G, mscores[list(G.nodes)], self.alpha)
        ranked = aggregate_by_service(pr)
        rest = aggregate_by_service(mscores.drop(index=list(G.nodes), errors="ignore"))
        return list(ranked.index) + [s for s in rest.index if s not in ranked.index]


class RandomRCA(RCAMethod):
    """Taban çizgisi: servisleri rastgele sıralar.

    Tohum, verilen `seed` ile vakanın kolon kümesi ve zaman aralığından türetilir;
    böylece her vaka farklı ama tekrar üretilebilir bir sıralama alır.
    """

    name = "random"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def rank(self, metrics, anomaly_time):
        services = sorted({service_of(c) for c in metrics.columns})
        key = f"{self.seed}|{metrics.index[0]}|{','.join(metrics.columns)}".encode()
        rng = np.random.default_rng(zlib.crc32(key))
        return list(rng.permutation(services))


RCA_METHODS = {cls.name: cls for cls in (BaroRCA, BaroNonZeroRCA, NSigmaRCA, CorrPageRankRCA, PCPageRankRCA,
                                         RandomRCA)}
