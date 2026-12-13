"""Experimental V4: separate cycle direction, momentum and price confirmation.

V3 remains the production baseline. All thresholds below are hypotheses.
Missing inputs remain unknown; do not silently substitute zero.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import cycles as C

WEIGHTS = {
    "E": {"earn_level": .20, "earn_momentum": .25, "revisions": .35, "real_eli": .20},
    "M": {"rates": .35, "quantity": .30, "policy": .25, "funding": .10},
    "R": {"credit": .45, "volatility": .30, "conditions": .25},
}

def group_score(parts, weights, min_coverage=.65):
    """Fixed group weights; report coverage; no score below minimum coverage."""
    x = parts.reindex(columns=list(weights))
    w = pd.Series(weights)
    coverage = x.notna().mul(w).sum(axis=1)
    score = x.mul(w).sum(axis=1, min_count=1).div(coverage.where(coverage > 0))
    return score.where(coverage >= min_coverage - 1e-12), coverage

def mean_available(*parts):
    return pd.concat(parts, axis=1).mean(axis=1)

def features(p, q, pol, x, optional=None):
    """Monthly inputs; optional series must be point-in-time aligned to p.index.

    revisions: fixed fiscal-period consensus EPS revision (%), not rolling horizon.
    policy: expected policy easing (percentage points), positive = easier.
    funding: SOFR-IORB spread (percentage points), positive = tighter.
    reserves: bank reserve balances; hy_oas: HY option-adjusted spread (pp).
    Optional series are never fabricated. Net liquidity is a proxy, not fund flows.
    """
    optional = {} if optional is None else optional
    idx = p.index
    def series(key):
        return optional.get(key, pd.Series(np.nan, index=idx)).reindex(idx)
    z = C.ez
    ep = q.set_index("avail")[["g", "dg"]].sort_index()
    ep = ep[~ep.index.duplicated(keep="last")].reindex(idx, method="ffill")
    # Avoid double voting through curve and Baa spread in the earnings score.
    raw = C.eli_components(p)
    real_eli = raw[["NIPA企业利润同比", "制造业工时同比", "初请6m下降", "建筑许可同比"]].apply(z)
    real_eli = real_eli.mean(axis=1).where(real_eli.notna().sum(axis=1) >= 3)
    # Forecast diagnostics remain separate from this candidate score.
    rates = mean_available(-z(p["real10"]), -z(pol["real_ff"]))
    netliq = p["netliq"]
    quantity = mean_available(z(x["realm2"]), z(netliq.diff(3)), z(series("reserves").diff(3)))
    hy = series("hy_oas")
    # Same credit subscore: Baa is explicitly a fallback, not an extra vote.
    credit = mean_available(-z(hy), -z(hy.diff(1))).combine_first(
        mean_available(-z(x["spread"]), -z(x["spread"].diff(3))))
    vol = mean_available(-z(p["vix"]), -z(p["vix_term"])).combine_first(-z(x["rvol"]))
    # NFCI credit is a diagnostic only when broad NFCI is the fallback:
    # residual overlap with credit and volatility must be measured in backtests.
    conditions = -z(p["nfci"])
    return pd.DataFrame({
        "earn_level": z(ep["g"]), "earn_momentum": z(ep["dg"]),
        "revisions": z(series("revisions")), "real_eli": real_eli,
        "rates": rates, "quantity": quantity, "policy": z(series("policy")),
        "funding": -z(series("funding")), "credit": credit,
        "volatility": vol, "conditions": conditions,
    }, index=idx)

def cycle_scores(parts, min_coverage=.65):
    out = pd.DataFrame(index=parts.index)
    for k, w in WEIGHTS.items():
        out[k], out[k+"_coverage"] = group_score(parts, w, min_coverage)
        smooth = out[k].rolling(3, min_periods=3).mean()
        out[k+"_momentum"] = smooth.diff(3)
        out[k+"_acceleration"] = out[k+"_momentum"].diff(3)
    return out

def valuation(p, x):
    # TIPS and backward-looking CPI proxies are ranked independently;
    # never splice them and then compute one historical percentile.
    from .three import pct_rank_expanding
    tips_gap = 100 / p["cape"] - p["real10"]
    return pd.DataFrame({"tips_gap": tips_gap,
                         "tips_percentile": pct_rank_expanding(tips_gap),
                         "legacy_gap": x["cape_yield_gap"],
                         "legacy_percentile": pct_rank_expanding(x["cape_yield_gap"])},
                        index=p.index)

def phase(row, threshold=.5, momentum_threshold=.15):
    """Research-only six-stage candidate; mixed/unknown is a valid result."""
    keys = ["E", "M", "R"]
    s = row.reindex(keys)
    d = pd.Series([row.get(k+"_momentum", np.nan) for k in keys], index=keys)
    if s.isna().any() or d.isna().any():
        return "数据不足"
    neg = int((s <= -threshold).sum())
    pos = int((s >= threshold).sum())
    weak = int((d <= -momentum_threshold).sum())
    improve = int((d >= momentum_threshold).sum())
    price = row.get("price", None)
    val = row.get("valuation_percentile", np.nan)
    fragile = pd.notna(val) and val <= .15
    if price not in ("趋势向上", "调整中", "技术性熊市"):
        return "数据不足"
    if neg >= 2 and improve >= 2:
        return "熊市筑底观察"
    if neg >= 2 and weak >= 1:
        return "熊市下行观察"
    if price != "趋势向上" and weak >= 2:
        return "牛熊转换观察"
    if weak >= 1 and (fragile or neg >= 1):
        return "牛市后期观察" if price == "趋势向上" else "牛熊转换观察"
    if pos >= 2 and weak == 0 and price == "趋势向上":
        return "牛市扩张观察"
    if improve >= 2 and neg <= 1:
        return "牛市初期观察"
    return "混合/中性"

def research_panel(p, q, pol, x, v3, optional=None):
    parts = features(p, q, pol, x, optional)
    out = cycle_scores(parts).join(valuation(p, x))
    out["price"] = v3["价格状态"]
    # Prefer TIPS; retain separate proxy and disclose source.
    out["valuation_percentile"] = out["tips_percentile"].combine_first(out["legacy_percentile"])
    out["valuation_source"] = np.where(out["tips_percentile"].notna(), "TIPS",
        np.where(out["legacy_percentile"].notna(), "legacy_CPI_proxy", "unknown"))
    out["stage"] = out.apply(phase, axis=1)
    out["v3_baseline"] = v3["判定"]
    return out, parts
