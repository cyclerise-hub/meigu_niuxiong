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
    print(earn.tail(4).T); print(path); print(quality); print(comps); print(now); print(pd.DataFrame(epi)); print(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
