"""信号与状态机。

框架 = 趋势（价格自己说话） × 宏观-信用风险（熊市的燃料），估值只做幅度/赔率覆盖层，不参与择时。

参数全部取自文献/业界通行值，未做样本内优化：
  趋势   : 月末收盘 vs 10 个月均线 (Faber 2007)；12 个月动量作强度
  曲线   : 10Y-3M 在过去 18 个月内曾倒挂 (Estrella & Mishkin 1996; 倒挂领先衰退 6-24 个月)
  就业   : 失业率 3MMA 较前 12 个月低点上升 ≥0.3pp（Sahm rule 0.5pp 的提前档；0.5 触发时衰退通常已开始）
  初请   : 月均初请同比 ≥ +15%
  信用   : Baa-10Y 利差 6 个月扩大 ≥ +0.5pp
  金融条件: NFCI > 0（紧于历史均值）
  利率冲击: 10Y 收益率 12 个月上行 ≥1.5pp（非衰退型熊市的发动机：1966/1987/2022）
            注：该因子是在观察到 1987、2022 漏报后加入的，含事后成分；阈值 1.0-2.0pp 结果稳定
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STATES = ["牛市-扩张", "牛市-晚周期", "复苏初期", "牛市回调", "熊市预警", "熊市"]
STATE_EN = {"牛市-扩张": "Bull", "牛市-晚周期": "Late-cycle", "复苏初期": "Recovery",
            "牛市回调": "Correction", "熊市预警": "Bear-watch", "熊市": "Bear"}
# 示意仓位：先验设定，非优化结果
ALLOC = {"牛市-扩张": 1.0, "牛市-晚周期": 0.75, "复苏初期": 1.0, "牛市回调": 1.0, "熊市预警": 0.5, "熊市": 0.2}

RISK_ELEVATED, RISK_HIGH = 0.25, 0.5


def signals(p: pd.DataFrame) -> pd.DataFrame:
    s = pd.DataFrame(index=p.index)
    # ---- 趋势 ----
    s["sma10"] = p["spx"].rolling(10).mean()
    s["trend_up"] = p["spx"] > s["sma10"]
    s["mom12"] = p["spx"].pct_change(12)
    s["dd"] = p["spx"] / p["spx"].cummax() - 1

    # ---- 宏观-信用（缺数据处为 NaN，按可得信号求均值）----
    m = p.ffill(limit=1)  # 仅允许月内未出数的最新月沿用上月
    curve = m["gs10"] - m["tb3"]
    s["curve"] = curve
    w = pd.DataFrame(index=p.index)
    w["曲线倒挂(18m内)"] = (curve < 0).astype(float).rolling(18, min_periods=18).max().where(curve.notna())

    u3 = m["unrate"].rolling(3).mean()
    s["sahm_gap"] = u3 - u3.shift(1).rolling(12).min()
    w["就业恶化(Sahm≥0.3)"] = (s["sahm_gap"] >= 0.3).astype(float).where(s["sahm_gap"].notna())

    cl_yoy = m["claims"] / m["claims"].shift(12) - 1
    s["claims_yoy"] = cl_yoy
    w["初请同比≥15%"] = (cl_yoy >= 0.15).astype(float).where(cl_yoy.notna())

    spread = m["baa"] - m["gs10"]
    s["credit"] = spread
    s["credit_chg6"] = spread - spread.shift(6)
    w["信用利差6m扩≥50bp"] = (s["credit_chg6"] >= 0.5).astype(float).where(s["credit_chg6"].notna())

    s["nfci"] = m["nfci"]
    w["金融条件偏紧(NFCI>0)"] = (m["nfci"] > 0).astype(float).where(m["nfci"].notna())

    s["rate_chg12"] = m["gs10"] - m["gs10"].shift(12)
    w["利率冲击(10Y 12m↑≥150bp)"] = (s["rate_chg12"] >= 1.5).astype(float).where(s["rate_chg12"].notna())

    s["n_avail"] = w.notna().sum(axis=1)
    s["macro_risk"] = w.mean(axis=1).where(s["n_avail"] >= 3)
    for c in w:
        s["w:" + c] = w[c]

    # ---- 估值覆盖层（实时扩展分位，无前视）----
    s["cape"] = p["cape"]
    s["cape_pct"] = p["cape"].expanding(120).rank(pct=True)
    infl = p["cpi"].pct_change(12) * 100
    s["ecy"] = 100 / p["cape"] - (p["gs10"] - infl)  # 超额 CAPE 收益率 (pp)
    return s


def classify(s: pd.DataFrame) -> pd.Series:
    st = pd.Series(index=s.index, dtype="object")
    last_bear = None
    for t, r in s.iterrows():
        risk = r["macro_risk"]
        if pd.isna(risk) or pd.isna(r["sma10"]):
            continue
        if r["trend_up"]:
            if last_bear is not None and (t - last_bear).days <= 366 and risk >= RISK_ELEVATED:
                x = "复苏初期"
            else:
                x = "牛市-扩张" if risk < RISK_ELEVATED else "牛市-晚周期"
        else:
            x = "牛市回调" if risk < RISK_ELEVATED else ("熊市预警" if risk < RISK_HIGH else "熊市")
        if x == "熊市":
            last_bear = t
        st[t] = x
    return st
