"""评估：分状态前瞻收益、熊市识别时效、示意性仓位策略 vs 基准。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import ALLOC, STATES


def fwd_stats(p: pd.DataFrame, st: pd.Series, bear_m: pd.Series) -> pd.DataFrame:
    px = p["spx"]
    bear_m = bear_m.reindex(st.index)
    rows = []
    fwd = {h: px.shift(-h) / px - 1 for h in (3, 6, 12)}
    # 未来 12 个月最大回撤
    fmdd = pd.Series(np.nan, index=px.index)
    v = px.values
    for i in range(len(v) - 12):
        w = v[i:i + 13]
        fmdd.iloc[i] = (w / np.maximum.accumulate(w) - 1).min()
    fwd = {h: f.reindex(st.index) for h, f in fwd.items()}
    fmdd = fmdd.reindex(st.index)
    for k in STATES:
        m = st == k
        if m.sum() == 0:
            continue
        r = {"状态": k, "月数": int(m.sum()), "占比": m.mean() / st.notna().mean()}
        for h, f in fwd.items():
            r[f"{h}m均值"] = f[m].mean()
            r[f"{h}m胜率"] = (f[m] > 0).mean()
        r["12m中位"] = fwd[12][m].median()
        r["未来12m最大回撤均值"] = fmdd[m].mean()
        r["处于事后熊市概率"] = (bear_m[m] == "bear").mean()
        rows.append(r)
    return pd.DataFrame(rows).set_index("状态")


def perf(r: pd.Series, cash: pd.Series) -> dict:
    r = r.dropna(); c = cash.reindex(r.index)
    nav = (1 + r).cumprod()
    yrs = len(r) / 12
    ex = r - c
    return {"CAGR": nav.iloc[-1] ** (1 / yrs) - 1, "波动率": r.std() * np.sqrt(12),
            "Sharpe": ex.mean() / ex.std() * np.sqrt(12),
            "最大回撤": (nav / nav.cummax() - 1).min(), "终值倍数": nav.iloc[-1]}


def strategies(p: pd.DataFrame, s: pd.DataFrame, st: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid = st.dropna().index
    w_reg = st.map(ALLOC).shift(1)                 # 月末信号，下月执行
    w_sma = s["trend_up"].astype(float).shift(1)
    tr, cash = p["tr"], p["cash"]
    rets = pd.DataFrame({
        "买入持有": tr,
        "10月均线(纯趋势)": w_sma * tr + (1 - w_sma) * cash,
        "本系统(趋势×宏观)": w_reg * tr + (1 - w_reg) * cash,
    }).loc[valid[1]:valid[-1]]
    stats = pd.DataFrame({k: perf(rets[k], cash) for k in rets}).T
    turn = pd.Series({"买入持有": 0, "10月均线(纯趋势)": w_sma.loc[rets.index].diff().abs().sum() / (len(rets) / 12),
                      "本系统(趋势×宏观)": w_reg.loc[rets.index].diff().abs().sum() / (len(rets) / 12)})
    stats["年换手"] = turn
    stats["平均仓位"] = [1.0, w_sma.loc[rets.index].mean(), w_reg.loc[rets.index].mean()]
    return stats, rets


def bear_episodes(bears: pd.DataFrame, p: pd.DataFrame, st: pd.Series, usrec: pd.Series) -> pd.DataFrame:
    px = p["spx"]
    out = []
    for _, b in bears.iterrows():
        pk, tr = b["peak"], b["trough"]
        if pk < st.dropna().index[0]:
            continue
        win = st.loc[pk - pd.DateOffset(months=12): tr + pd.DateOffset(months=6)]
        alarm = win[win.isin(["熊市预警", "熊市"])]
        first = alarm.index[0] if len(alarm) else None
        rec = bool(usrec.loc[pk - pd.DateOffset(months=6): tr + pd.DateOffset(months=6)].max() == 1)
        pk_m = px.loc[:pk].index[-1] if pk in px.index else px.loc[:pk + pd.offsets.MonthEnd(0)].index[-1]
        out.append({
            "前高": pk.date(), "低点": tr.date(), "跌幅": b["depth"], "历时(天)": b["days"],
            "伴随衰退": rec,
            "首次预警月": first.date() if first is not None else None,
            "预警距前高(月)": round((first - pk).days / 30.4) if first is not None else None,
            "预警时已跌": (px.loc[first] / px.loc[:first].loc[pk_m:].max() - 1) if first is not None else None,
            "期间判定为'熊市'月数": int((win.loc[pk:tr + pd.offsets.MonthEnd(0)] == "熊市").sum()),
            "进行中": b["ongoing"],
        })
    return pd.DataFrame(out)
