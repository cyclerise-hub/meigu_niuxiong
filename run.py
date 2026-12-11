"""美股盈利周期 × 货币政策周期：python run.py [--refresh]
输出 output/*.json（看板数据，{rows, meta}）与同名 CSV。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from regime import cycles as C
from regime import data

OUT = Path(__file__).resolve().parent / "output"
SRC = "\n\n".join(f"# ==== {f.name} ====\n{f.read_text()}" for f in
                  [Path(__file__), *sorted((Path(__file__).parent / "regime").glob("*.py"))])


def _c(v):
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else round(float(v), 4)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    return None if v is pd.NaT else v


def dump(name: str, df: pd.DataFrame, note: str) -> None:
    rows = [{k: _c(v) for k, v in r.items()} for r in df.to_dict("records")]
    meta = [{"label": "代码", "value": SRC, "type": "code", "lang": "python"},
            {"label": "说明", "value": note},
            {"label": "生成时间", "value": datetime.now(timezone.utc).isoformat(timespec="seconds")}]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False))
    df.to_csv(OUT / f"{name}.csv", index=False)


def main():
    if "--refresh" in sys.argv:
        data.refresh()
    OUT.mkdir(exist_ok=True)
    p = data.monthly_panel()
    rec = p["usrec"]

    # ================= 盈利周期 =================
    q = C.eps_quarterly()
    eli_m, eli_z = C.eli(p)
    fc = C.eps_forecast(q, eli_m)
    recq = rec.resample("QE").max().reindex(q.index)
    earn = pd.DataFrame({
        "季度": q.index.strftime("%Y-%m"), "EPS": q["eps"], "增速": q["g"], "增速2Q变化": q["dg"],
        "阶段": q["phase"], "可得月份": q["avail"].dt.strftime("%Y-%m"),
        "ELI": fc["eli"], "预测2Q后": fc["f2"], "预测4Q后": fc["f4"], "误差2Q": fc["se2"], "误差4Q": fc["se4"],
        "NBER衰退": recq,
    }).loc["1960":]
    dump("earnings_history", earn, "S&P 500 滚动 12 个月报告 EPS（Shiller 数据集），季度；增速为对数同比，截断 ±50%。"
         "预测为滚动样本外 OLS：未来增速 ~ ELI + 当期增速。")

    last = q.dropna(subset=["g"]).index[-1]
    lf = fc.loc[last]
    path = pd.DataFrame([
        {"季度": last.strftime("%Y-%m"), "类型": "实际", "增速": lf["g"], "下沿": lf["g"], "上沿": lf["g"]},
        {"季度": (last + pd.offsets.QuarterEnd(2)).strftime("%Y-%m"), "类型": "预测",
         "增速": lf["f2"], "下沿": lf["f2"] - lf["se2"], "上沿": lf["f2"] + lf["se2"]},
        {"季度": (last + pd.offsets.QuarterEnd(4)).strftime("%Y-%m"), "类型": "预测",
         "增速": lf["f4"], "下沿": lf["f4"] - lf["se4"], "上沿": lf["f4"] + lf["se4"]},
    ])
    dump("earnings_forecast", path, f"基于 {last:%Y-%m} 季度 EPS（{lf['avail']:%Y-%m} 可得）与当月 ELI 的预测；区间为 ±1 倍样本内残差标准差。")

    quality = pd.DataFrame([
        {"期限": "2 个季度", "样本外R²(对朴素)": C.oos_r2(fc["f2"], fc["y2"], fc["naive2"]),
         "样本外R²(对均值)": C.oos_r2(fc["f2"], fc["y2"], fc["mean2"]),
         "方向命中": float((np.sign(fc["f2"] - fc["g"]) == np.sign(fc["y2"] - fc["g"]))[fc["y2"].notna() & fc["f2"].notna()].mean()),
         "正负号命中": float((np.sign(fc["f2"]) == np.sign(fc["y2"]))[fc["y2"].notna() & fc["f2"].notna()].mean()),
         "样本": f"{fc['f2'].first_valid_index():%Y}–{fc['y2'].last_valid_index():%Y}"},
        {"期限": "4 个季度", "样本外R²(对朴素)": C.oos_r2(fc["f4"], fc["y4"], fc["naive4"]),
         "样本外R²(对均值)": C.oos_r2(fc["f4"], fc["y4"], fc["mean4"]),
         "方向命中": float((np.sign(fc["f4"] - fc["g"]) == np.sign(fc["y4"] - fc["g"]))[fc["y4"].notna() & fc["f4"].notna()].mean()),
         "正负号命中": float((np.sign(fc["f4"]) == np.sign(fc["y4"]))[fc["y4"].notna() & fc["f4"].notna()].mean()),
         "样本": f"{fc['f4'].first_valid_index():%Y}–{fc['y4'].last_valid_index():%Y}"},
    ])
    dump("earnings_quality", quality, "朴素 = 未来增速等于当前增速；均值 = 训练期平均增速。R²>0 表示优于对照。")

    comp_raw = C.eli_components(p)
    cz = eli_z.iloc[-1]
    cr = comp_raw.ffill().iloc[-1]
    comps = pd.DataFrame({"指标": cz.index, "最新值": [cr[k] for k in cz.index], "z分": cz.values,
                          "数据截至": [comp_raw[k].last_valid_index().strftime("%Y-%m") for k in cz.index]})
    dump("eli_components", comps, "EPS 领先指数成分（正 z = 利好未来盈利增速）。")

    # ================= 货币政策周期 =================
    d = C.policy_monthly(p)
    pol = pd.DataFrame({
        "月份": d.index.strftime("%Y-%m"), "联邦基金": d["ff"], "目标上限": d["target"], "阶段": d["phase"],
        "距上次调整(月)": d["months_since_move"], "泰勒规则": d["taylor"], "规则缺口": d["taylor_gap"],
        "核心PCE同比": d["core_pce"], "核心PCE3m年化": d["core_pce_3m"], "失业率": d["unrate"], "自然失业率": d["nrou"],
        "实际政策利率": d["real_ff"], "市场隐含12m变化": d["mkt_12m"], "NBER衰退": rec, "阶段数据": d["phase_quality"],
    }).loc["1960":]
    dump("policy_history", pol, "联邦基金为月均有效利率；目标上限 1982-09 起。泰勒规则 r*=0.5、核心 PCE、CBO 自然失业率。"
         "市场隐含 12 个月变化 ≈ 2×(1Y 国债 − 有效联邦基金)。")

    lp = d.dropna(subset=["ff"]).iloc[-1]
    lt = d.dropna(subset=["taylor"]).iloc[-1]
    lm = d.dropna(subset=["mkt_12m"]).iloc[-1]
    ff_now = data.fred("DFF").iloc[-1]
    now = pd.DataFrame([
        {"项目": "有效联邦基金（最新日）", "数值": ff_now, "单位": "%", "截至": data.fred("DFF").index[-1].strftime("%Y-%m-%d")},
        {"项目": "目标区间上限", "数值": d["target"].dropna().iloc[-1], "单位": "%", "截至": data.fred("DFEDTARU").index[-1].strftime("%Y-%m-%d")},
        {"项目": "政策阶段", "数值": None, "文本": lp["phase"], "单位": "", "截至": d.dropna(subset=["ff"]).index[-1].strftime("%Y-%m")},
        {"项目": "距上次调整", "数值": lp["months_since_move"], "单位": "月", "截至": d.dropna(subset=["ff"]).index[-1].strftime("%Y-%m")},
        {"项目": "市场隐含未来12个月变化", "数值": lm["mkt_12m"], "单位": "pp", "截至": d.dropna(subset=["mkt_12m"]).index[-1].strftime("%Y-%m")},
        {"项目": "2Y − 有效联邦基金", "数值": (data.fred("DGS2").iloc[-1] - ff_now), "单位": "pp", "截至": data.fred("DGS2").index[-1].strftime("%Y-%m-%d")},
        {"项目": "泰勒规则利率", "数值": lt["taylor"], "单位": "%", "截至": d.dropna(subset=["taylor"]).index[-1].strftime("%Y-%m")},
        {"项目": "规则缺口（规则 − 现行）", "数值": lt["taylor_gap"], "单位": "pp", "截至": d.dropna(subset=["taylor"]).index[-1].strftime("%Y-%m")},
        {"项目": "核心PCE同比", "数值": d["core_pce"].dropna().iloc[-1], "单位": "%", "截至": d.dropna(subset=["core_pce"]).index[-1].strftime("%Y-%m")},
        {"项目": "核心PCE 3个月年化", "数值": d["core_pce_3m"].dropna().iloc[-1], "单位": "%", "截至": d.dropna(subset=["core_pce"]).index[-1].strftime("%Y-%m")},
        {"项目": "失业率 − 自然失业率", "数值": lt["unrate"] - lt["nrou"], "单位": "pp", "截至": d.dropna(subset=["taylor"]).index[-1].strftime("%Y-%m")},
        {"项目": "实际政策利率", "数值": lt["real_ff"], "单位": "%", "截至": d.dropna(subset=["taylor"]).index[-1].strftime("%Y-%m")},
    ])
    now["文本"] = now.get("文本")
    dump("policy_now", now, "货币政策最新读数。")

    mq = C.monetary_forecast_quality(d)
    dump("policy_quality", pd.DataFrame([{"指标": k, "数值": v if not isinstance(v, str) else None, "文本": v if isinstance(v, str) else None} for k, v in mq.items()]),
         "两种政策前瞻信号对未来 12 个月联邦基金实际变化的历史解释力（1990 年以来）。")

    # 重启加息：降息结束后 18 个月内重新加息（官方目标时代）
    ph = d["phase"]
    starts = ph[(ph == "加息") & (ph.shift(1) != "加息")].index
    epi = []
    epm = q.dropna(subset=["phase"]).set_index("avail")[["phase", "g"]]
    epm = epm[~epm.index.duplicated(keep="last")].reindex(p.index, method="ffill")
    for s in starts:
        prev = ph.loc[:s].iloc[:-1]
        if not (prev == "降息").any() or s < pd.Timestamp("1982-09-30"):
            continue
        tg = pd.concat([data.fred("DFEDTAR"), data.fred("DFEDTARU")]).sort_index().diff()
        lc = tg[(tg < 0) & (tg.index <= s)].index.max()   # 最后一次实际降息的日期
        gap = (s.year - lc.year) * 12 + s.month - lc.month
        if gap > 18 or gap < 3:
            continue
        cuts = tg[(tg < 0) & (tg.index > s - pd.DateOffset(months=36)) & (tg.index <= s)].sum()
        if cuts > -0.74:  # 只看真正的降息周期（36 个月内累计降息 ≥75bp）且暂停 ≥3 个月后的重启加息
            continue
        f = lambda h: (p["spx"].shift(-h) / p["spx"] - 1).get(s)
        epi.append({"重启加息月": s.strftime("%Y-%m"), "距上次降息(月)": gap, "当时盈利阶段": epm["phase"].get(s),
                    "当时EPS增速": epm["g"].get(s), "S&P 6个月后": f(6), "S&P 12个月后": f(12),
                    "此后加息次数(12m内)": None})
    tgt = pd.concat([data.fred("DFEDTAR"), data.fred("DFEDTARU")]).sort_index()
    mv = tgt.diff(); mv = mv[mv.abs() >= 0.1]
    for e in epi:
        s = pd.Timestamp(e["重启加息月"]) + pd.offsets.MonthEnd(0)
        w = mv[(mv.index > s - pd.offsets.MonthBegin(1)) & (mv.index <= s + pd.DateOffset(months=12))]
        e["此后加息次数(12m内)"] = int((w > 0).sum())
        e["12m内累计(bp)"] = int(round(w.sum() * 100))
    dump("rehike_episodes", pd.DataFrame(epi), "官方目标利率时代，一轮降息（36 个月内累计 ≥75bp）结束、暂停 3–18 个月后重新加息的案例；12m 内累计为净变化；进行中的案例后续数字为空。")

    # ================= 周期时钟 =================
    f12 = p["spx"].shift(-12) / p["spx"] - 1
    clk = pd.DataFrame({"盈利阶段": epm["phase"], "政策阶段": d["phase"], "f12": f12}).loc["1960":]
    cur_e, cur_p = clk["盈利阶段"].dropna().iloc[-1], clk["政策阶段"].dropna().iloc[-1]
    rows = []
    for e_ in C.EARN_PHASES:
        for p_ in C.POL_PHASES:
            x = clk[(clk["盈利阶段"] == e_) & (clk["政策阶段"] == p_)]["f12"].dropna()
            rows.append({"盈利阶段": e_, "政策阶段": p_, "组合": f"{e_}×{p_}", "月数": len(x),
                         "12m均值": x.mean() if len(x) else None, "12m中位": x.median() if len(x) else None,
                         "12m胜率": (x > 0).mean() if len(x) else None, "当前": e_ == cur_e and p_ == cur_p})
    allx = clk["f12"].dropna()
    rows.append({"盈利阶段": "全部", "政策阶段": "全部", "组合": "无条件", "月数": len(allx), "12m均值": allx.mean(),
                 "12m中位": allx.median(), "12m胜率": (allx > 0).mean(), "当前": False})
    dump("cycle_clock", pd.DataFrame(rows), "S&P 500 未来 12 个月价格收益（不含股息），1960 年以来月度样本。")
    # ================= 大盘牛熊判断 =================
    v = C.verdict_monthly(p, fc, d)
    spx_d = data.yahoo("^GSPC")
    bear_m = (C.bear_phases(spx_d).resample("ME").last() == "bear").reindex(p.index)
    v["事后熊市"] = bear_m
    v["6个月后处于熊市"] = bear_m.shift(-6)
    v["f12"] = p["spx"].shift(-12) / p["spx"] - 1
    hist_v = v.loc["1981":].dropna(subset=["基本面判定", "f12"])

    def stats(gcols):
        out = []
        for k, x in hist_v.groupby(gcols):
            k = k if isinstance(k, tuple) else (k,)
            out.append({**dict(zip(gcols, k)), "月数": len(x), "12m均值": x["f12"].mean(), "12m胜率": (x["f12"] > 0).mean(),
                        "当时已处熊市": x["事后熊市"].mean(), "6个月后处于熊市": x["6个月后处于熊市"].mean()})
        return pd.DataFrame(out)
    order = ["牛市", "牛市（脆弱）", "熊市风险", "熊市"]
    s1 = stats(["基本面判定"]); s1["序"] = s1["基本面判定"].map(order.index); s1 = s1.sort_values("序").drop(columns="序")
    allr = {"基本面判定": "无条件", "月数": len(hist_v), "12m均值": hist_v["f12"].mean(), "12m胜率": (hist_v["f12"] > 0).mean(),
            "当时已处熊市": hist_v["事后熊市"].mean(), "6个月后处于熊市": hist_v["6个月后处于熊市"].mean()}
    s1 = pd.concat([s1, pd.DataFrame([allr])], ignore_index=True)
    cur = v.dropna(subset=["基本面判定"]).iloc[-1]
    s1["当前"] = s1["基本面判定"] == cur["基本面判定"]
    dump("verdict_stats", s1, "1981 年以来月度样本：各基本面判定之后 S&P 500 未来 12 个月价格收益，以及事后（20% 规则）是否处于熊市。")
    s2 = stats(["E", "P"]).rename(columns={"E": "盈利信号", "P": "政策信号"})
    s2["当前"] = (s2["盈利信号"] == cur["E"]) & (s2["政策信号"] == cur["P"])
    dump("verdict_matrix", s2, "盈利信号 × 政策信号 的细分统计，1981 年以来。")

    vh = v.loc[v.index[-48]:, ["E", "P", "基本面判定", "价格状态", "回撤", "g", "f4", "m"]].copy()
    vh.insert(0, "月份", vh.index.strftime("%Y-%m"))
    dump("verdict_history", vh, "最近 48 个月的逐月判定。盈利信号按 EPS 可得月份更新（季末后 2 个月）。")

    # 翻转触发线
    b = C.eps_fit_latest(q, eli_m)
    g_now = q["g"].dropna().iloc[-1]
    eli_now = eli_m.dropna().iloc[-1]
    eli_star = -(b[0] + b[2] * g_now) / b[1]
    ff_d = data.fred("DFF").iloc[-1]; one_d = data.fred("DGS1").iloc[-1]
    ath = spx_d.cummax().iloc[-1]; close = spx_d.iloc[-1]
    sma10_now = p["spx"].rolling(10).mean().iloc[-1]
    price_state = "技术性熊市" if close / ath - 1 <= -0.2 else ("调整中" if close < sma10_now else "趋势向上")
    verdict = cur["基本面判定"]
    combo = {("牛市", "趋势向上"): "牛市", ("牛市", "调整中"): "牛市中的调整",
             ("牛市", "技术性熊市"): "技术性熊市（基本面未确认）",
             ("牛市（脆弱）", "趋势向上"): "牛市（脆弱）", ("牛市（脆弱）", "调整中"): "牛市（脆弱）中的调整",
             ("牛市（脆弱）", "技术性熊市"): "熊市（价格先行）",
             ("熊市风险", "趋势向上"): "熊市风险上升（价格尚未确认）", ("熊市风险", "调整中"): "熊市风险上升",
             ("熊市风险", "技术性熊市"): "熊市", ("熊市", "趋势向上"): "熊市（价格背离，可能在筑底）",
             ("熊市", "调整中"): "熊市", ("熊市", "技术性熊市"): "熊市"}
    final = combo[(verdict, price_state)]
    if verdict == "牛市" and cur["P"] == "紧缩" and price_state == "调整中":
        final = "牛市中的估值型调整"
    judg = pd.DataFrame([
        {"项目": "综合判断", "值": None, "文本": final, "说明": f"基本面「{verdict}」+ 价格「{price_state}」"},
        {"项目": "基本面判定", "值": None, "文本": verdict, "说明": f"盈利「{cur['E']}」× 政策「{cur['P']}」"},
        {"项目": "盈利信号", "值": None, "文本": cur["E"], "说明": f"当期增速 {cur['g']*100:+.1f}%，4 个季度后预测 {cur['f4']*100:+.1f}%"},
        {"项目": "政策信号", "值": None, "文本": cur["P"], "说明": f"市场隐含未来 12 个月 {cur['m']*100:+.0f}bp"},
        {"项目": "价格状态", "值": None, "文本": price_state, "说明": f"距历史高点 {(close/ath-1)*100:+.1f}%，收盘 {close:,.0f}，10 个月均线 {sma10_now:,.0f}"},
        {"项目": "判断月份", "值": None, "文本": v.index[-1].strftime("%Y-%m"), "说明": f"价格截至 {spx_d.index[-1]:%Y-%m-%d}；当月未结束，为临时判断"},
    ])
    dump("judgment", judg, C.VERDICT_RULES)
    trig = pd.DataFrame([
        {"触发": "盈利见顶 → 熊市风险", "指标": "EPS 领先指数", "当前": eli_now, "触发线": eli_star, "单位": "z",
         "距离": eli_now - eli_star, "条件": "领先指数跌破触发线 → 4 个季度后 EPS 预测转负"},
        {"触发": "市场定价降息 → 牛市（脆弱）", "指标": "1 年期国债收益率", "当前": one_d, "触发线": ff_d - 0.25, "单位": "%",
         "距离": one_d - (ff_d - 0.25), "条件": "1Y 低于联邦基金 25bp 以上 → 市场隐含 12 个月降息 ≥50bp"},
        {"触发": "技术性熊市", "指标": "S&P 500 收盘", "当前": close, "触发线": ath * 0.8, "单位": "点",
         "距离": close / (ath * 0.8) - 1, "条件": f"自历史高点 {ath:,.0f} 回撤 20%"},
        {"触发": "调整结束 → 趋势向上", "指标": "S&P 500 月末收盘", "当前": close, "触发线": sma10_now, "单位": "点",
         "距离": close / sma10_now - 1, "条件": "月末收盘重回 10 个月均线上方"},
    ])
    dump("triggers", trig, "判断翻转的触发线。盈利触发线由最新全样本回归反解：f4 = a + b·ELI + c·g = 0。")
    print(judg.to_string()); print(trig.to_string()); print(s1.round(3).to_string())

    print(earn.tail(4).T); print(path); print(quality); print(comps); print(now); print(pd.DataFrame(epi)); print(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
