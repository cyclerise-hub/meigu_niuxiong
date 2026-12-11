"""一键运行：python run.py [--refresh]
刷新数据（可选）→ 计算信号与状态 → 回测 → 导出 output/*.json（看板数据）与 output/*.csv。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from regime import backtest as bt
from regime import data, labels, model

OUT = Path(__file__).resolve().parent / "output"
CODE = Path(__file__).read_text()


def _clean(v):
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else round(float(v), 4)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (pd.Timestamp, datetime)):
        return v.strftime("%Y-%m-%d")
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return v if not hasattr(v, "isoformat") else v.isoformat()


def dump(name: str, df: pd.DataFrame, note: str) -> None:
    rows = [{k: _clean(v) for k, v in r.items()} for r in df.to_dict("records")]
    meta = [{"label": "run.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "说明", "value": note},
            {"label": "生成时间", "value": datetime.now(timezone.utc).isoformat(timespec="seconds")}]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False))
    df.to_csv(OUT / f"{name}.csv", index=False)


def current_snapshot(p, s, st, d) -> pd.DataFrame:
    spx = d["^GSPC"]; vix = d["^VIX"]
    sma200 = spx.rolling(200).mean()
    ratio = (d["RSP"] / d["SPY"]).dropna()
    last = s.dropna(subset=["macro_risk"]).iloc[-1]
    wcols = [c for c in s if c.startswith("w:")]
    rows = []

    def add(pillar, name, value, unit, rule, status, asof, src):
        rows.append({"支柱": pillar, "指标": name, "读数": value, "单位": unit, "规则": rule,
                     "状态": status, "数据日期": asof, "来源": src})

    ath = spx.cummax().iloc[-1]
    add("趋势", "S&P 500 收盘", spx.iloc[-1], "点", "—", "—", spx.index[-1], "Yahoo ^GSPC")
    add("趋势", "距历史高点", spx.iloc[-1] / ath - 1, "%", "≤-20% 为技术性熊市", "预警" if spx.iloc[-1] / ath - 1 <= -0.1 else "正常", spx.index[-1], "Yahoo ^GSPC")
    add("趋势", "相对 10 个月均线", p["spx"].iloc[-1] / last["sma10"] - 1, "%", "<0 趋势转弱（月末确认）",
        "预警" if p["spx"].iloc[-1] < last["sma10"] else "正常", spx.index[-1], "Yahoo ^GSPC，月末收盘")
    add("趋势", "相对 200 日均线", spx.iloc[-1] / sma200.iloc[-1] - 1, "%", "<0 趋势转弱（日频参考）",
        "预警" if spx.iloc[-1] < sma200.iloc[-1] else "正常", spx.index[-1], "Yahoo ^GSPC")
    add("趋势", "等权/市值加权 6 个月相对表现", ratio.iloc[-1] / ratio.iloc[-127] - 1, "%", "广度参考，不入模型",
        "参考", ratio.index[-1], "Yahoo RSP/SPY")
    names = {"曲线倒挂(18m内)": ("宏观", "10Y-3M 利差", d["T10Y3M"], "pp", "18 个月内曾 <0"),
             "就业恶化(Sahm≥0.3)": ("宏观", "失业率 3MMA - 前 12 月低点", None, "pp", "≥0.3"),
             "初请同比≥15%": ("宏观", "初请失业金 月均同比", None, "%", "≥+15%"),
             "信用利差6m扩≥50bp": ("信用", "Baa-10Y 利差 6 个月变化", None, "pp", "≥+0.5"),
             "金融条件偏紧(NFCI>0)": ("信用", "芝加哥联储 NFCI", d["NFCI"], "指数", ">0"),
             "利率冲击(10Y 12m↑≥150bp)": ("利率", "10Y 收益率 12 个月变化", None, "pp", "≥+1.5")}
    monthly = {"就业恶化(Sahm≥0.3)": "sahm_gap", "初请同比≥15%": "claims_yoy",
               "信用利差6m扩≥50bp": "credit_chg6", "利率冲击(10Y 12m↑≥150bp)": "rate_chg12"}
    for c in wcols:
        k = c[2:]
        pillar, nm, ser, unit, rule = names[k]
        flag = last[c]
        status = "预警" if flag == 1 else "正常"
        if ser is not None:
            add(pillar, nm, ser.iloc[-1], unit, rule, status, ser.index[-1], "FRED")
        else:
            raw = {"sahm_gap": "unrate", "claims_yoy": "claims", "credit_chg6": "baa", "rate_chg12": "gs10"}[monthly[k]]
            add(pillar, nm, last[monthly[k]], unit, rule, status, p[raw].last_valid_index(), "FRED（月度）")
    add("信用", "高收益债 OAS", d["BAMLH0A0HYM2"].iloc[-1], "pp", "参考，不入模型（历史仅约 3 年可得）",
        "参考", d["BAMLH0A0HYM2"].index[-1], "FRED / ICE BofA")
    add("情绪", "VIX", vix.iloc[-1], "点", "参考，不入模型", "参考", vix.index[-1], "Yahoo ^VIX")
    add("估值", "Shiller CAPE", last["cape"], "倍", "历史分位，仅作赔率", "参考", last.name, "Shiller / datasets")
    add("估值", "CAPE 历史分位(1928 起扩展窗口)", last["cape_pct"], "%", "—", "参考", last.name, "Shiller")
    add("估值", "超额 CAPE 收益率", s["ecy"].dropna().iloc[-1], "pp", "1/CAPE − (10Y − CPI 同比)", "参考", s["ecy"].last_valid_index(), "Shiller + FRED")
    df = pd.DataFrame(rows)
    df["数据日期"] = pd.to_datetime(df["数据日期"]).dt.strftime("%Y-%m-%d")
    return df


def main():
    if "--refresh" in sys.argv:
        data.refresh()
    OUT.mkdir(exist_ok=True)
    p = data.monthly_panel()
    s = model.signals(p)
    st = model.classify(s)
    d = data.daily_snapshot()
    lab, bears = labels.bull_bear_phases(d["^GSPC"])
    bear_m = lab.resample("ME").last().reindex(p.index)

    full_month = p.index[-1] if p.index[-1].month != pd.Timestamp.today().month else p.index[-2]
    ev = st.loc[:full_month]  # 回测只用完整月份

    hist = pd.DataFrame({
        "月份": p.index, "spx": p["spx"], "sma10": s["sma10"], "状态": st, "状态英文": st.map(model.STATE_EN),
        "宏观风险分": s["macro_risk"], "仓位": st.map(model.ALLOC), "事后牛熊": bear_m, "NBER衰退": p["usrec"],
        "回撤": s["dd"], "CAPE": s["cape"], "CAPE分位": s["cape_pct"],
        **{c[2:]: s[c] for c in s if c.startswith("w:")},
    }).dropna(subset=["状态"])
    hist["月份"] = hist["月份"].dt.strftime("%Y-%m")
    hist["临时读数"] = hist["月份"] == p.index[-1].strftime("%Y-%m")
    dump("regime_history", hist, "月度状态序列。最后一行若为当月，则为基于月内最新收盘的临时读数。")

    fs = bt.fwd_stats(p, ev, bear_m).reset_index()
    fs["仓位"] = fs["状态"].map(model.ALLOC)
    dump("state_stats", fs, f"各状态下 S&P 500 前瞻价格收益（不含股息）。样本 {ev.dropna().index[0]:%Y-%m} 至 {full_month:%Y-%m}。")

    stats, rets = bt.strategies(p, s, ev)
    dump("strategy_stats", stats.reset_index().rename(columns={"index": "策略"}),
         "含股息总回报近似；月末信号下月执行；现金=3M 国库券；无交易成本与税。")
    nav = (1 + rets.fillna(0)).cumprod().reset_index().rename(columns={"index": "月份"})
    nav["月份"] = nav["月份"].dt.strftime("%Y-%m")
    long = nav.melt(id_vars="月份", var_name="策略", value_name="净值")
    dump("strategy_nav", long, "净值（起点=1），对数刻度展示。")

    ep = bt.bear_episodes(bears, p, ev, p["usrec"])
    dump("bear_episodes", ep, "事后熊市（收盘自前高回撤≥20%，间隔<6个月的连续熊市合并）与系统首次预警（熊市预警/熊市状态）。")

    cur = current_snapshot(p, s, st, d)
    dump("current_signals", cur, "当前各指标读数与是否触发。")
    print(hist.tail(3).T)
    print(cur.to_string())


if __name__ == "__main__":
    main()
