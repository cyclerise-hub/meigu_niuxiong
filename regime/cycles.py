"""盈利周期与货币政策周期：历史曲线、阶段划分、前瞻。

盈利周期（季度）
  EPS = Shiller 数据集的 S&P 500 滚动 12 个月报告 EPS，取季末值，季末 +2 个月视为可得。
  增速 g = log(EPS_t / EPS_{t-4})，截断 ±50%（2008-09 资产减记导致极端值）。
  阶段：以 g 的水平与 2 个季度变化 Δg 划分
        复苏 g<0, Δg>0 │ 加速 g≥0, Δg>0 │ 放缓 g≥0, Δg≤0 │ 收缩 g<0, Δg≤0
  前瞻：EPS 领先指数（ELI）= 6 个领先指标扩展 z 的等权均值（符号按经济逻辑事先设定）：
        NIPA 企业利润同比、制造业周工时同比、Baa 利差 6 个月变化(负)、初请 6 个月变化(负)、
        10Y−3M 利差、建筑许可同比。
        预测 g(t+2Q)、g(t+4Q)：滚动样本外 OLS，自变量 = [ELI, 当期 g]。

货币政策周期（月度）
  阶段：按最近一次政策调整的方向与距今月数：6 个月内为“加息/降息”，之后为“加息后暂停/降息后暂停”。
        1982-09 起用官方目标利率调整记录；之前用 3 个月平均有效利率 3 个月内变动 ≥50bp 作代理（质量较低）。
  前瞻：
    市场隐含 12 个月变化 ≈ 2 × (1Y 国债 − 有效联邦基金)（1Y 收益率≈未来一年平均政策利率，忽略期限溢价）
    泰勒规则 = r* + π + 0.5(π−2) + (u*−u)，π=核心 PCE 同比，u*=CBO 自然失业率，r*=0.5（事先设定）
    规则缺口 = 泰勒规则 − 联邦基金；与市场隐含方向不一致即为“预期差”。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data

MIN_HIST = 120


def ez(x: pd.Series) -> pd.Series:
    """扩展窗口 z-score（只用当时及以前的数据，至少 10 年样本），截断 ±3。"""
    m = x.expanding(MIN_HIST).mean()
    s = x.expanding(MIN_HIST).std()
    return ((x - m) / s).clip(-3, 3)

R_STAR = 0.5
EPS_LAG_M = 2
EARN_PHASES = ["复苏", "加速", "放缓", "收缩"]
POL_PHASES = ["加息", "加息后暂停", "降息", "降息后暂停"]


# ---------------------------------------------------------------- 盈利
def eps_quarterly() -> pd.DataFrame:
    sh = data.shiller(); sh.index = sh.index + pd.offsets.MonthEnd(0)
    e = sh["Earnings"].dropna()
    q = e[e.index.month.isin([3, 6, 9, 12])].rename("eps").to_frame()
    q["g"] = np.log(q["eps"] / q["eps"].shift(4)).clip(-0.5, 0.5)
    q["dg"] = q["g"] - q["g"].shift(2)
    q["phase"] = np.select(
        [(q.g < 0) & (q.dg > 0), (q.g >= 0) & (q.dg > 0), (q.g >= 0) & (q.dg <= 0), (q.g < 0) & (q.dg <= 0)],
        EARN_PHASES, default=None)
    q.loc[q["dg"].isna(), "phase"] = None
    q["avail"] = q.index + pd.DateOffset(months=EPS_LAG_M) + pd.offsets.MonthEnd(0)
    return q


def eli_components(p: pd.DataFrame) -> pd.DataFrame:
    m = p.ffill(limit=1)
    cp = data.fred("CP"); cp.index = cp.index + pd.offsets.QuarterEnd(0)
    cpy = np.log(cp / cp.shift(4))
    cpy.index = cpy.index + pd.DateOffset(months=3) + pd.offsets.MonthEnd(0)  # 发布滞后约 3 个月
    cl3 = m["claims"].rolling(3).mean()
    spread = m["baa"] - m["gs10"]
    c = pd.DataFrame(index=p.index)
    c["NIPA企业利润同比"] = cpy.reindex(p.index).ffill(limit=3)
    c["制造业工时同比"] = m["awhman"] - m["awhman"].shift(12)
    c["Baa利差6m收窄"] = -(spread - spread.shift(6))
    c["初请6m下降"] = -(cl3 / cl3.shift(6) - 1)
    c["10Y-3M利差"] = m["gs10"] - m["tb3ms"]
    c["建筑许可同比"] = m["permit"] / m["permit"].shift(12) - 1
    return c


def eli(p: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    c = eli_components(p)
    z = c.apply(ez)
    return z.mean(axis=1).where(z.notna().sum(axis=1) >= 4), z


def ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    Xb = np.column_stack([np.ones(len(X)), X])
    return np.linalg.lstsq(Xb, y, rcond=None)[0]


def eps_forecast(q: pd.DataFrame, eli_m: pd.Series, start: str = "1980-03-31") -> pd.DataFrame:
    """滚动样本外预测。预测时点 = 季末 EPS 可得的月份（季末+2 月），用当月 ELI。"""
    df = q[["g", "avail"]].copy()
    df["eli"] = eli_m.reindex(df["avail"]).to_numpy()
    out = df.copy()
    for h in (2, 4):
        df[f"y{h}"] = df["g"].shift(-h)
        out[f"f{h}"] = np.nan; out[f"naive{h}"] = df["g"]; out[f"mean{h}"] = np.nan; out[f"se{h}"] = np.nan
        for t in df.index[df.index >= start]:
            tr = df.loc[:t - pd.DateOffset(months=3 * h)].dropna(subset=["g", "eli", f"y{h}"])
            if len(tr) < 40 or pd.isna(df.at[t, "eli"]):
                continue
            b = ols(tr[["eli", "g"]].to_numpy(), tr[f"y{h}"].to_numpy())
            res = tr[f"y{h}"] - (b[0] + tr[["eli", "g"]].to_numpy() @ b[1:])
            out.at[t, f"f{h}"] = b[0] + b[1] * df.at[t, "eli"] + b[2] * df.at[t, "g"]
            out.at[t, f"mean{h}"] = tr[f"y{h}"].mean()
            out.at[t, f"se{h}"] = res.std()
        out[f"y{h}"] = df[f"y{h}"]
    return out


def oos_r2(f: pd.Series, y: pd.Series, bench: pd.Series) -> float:
    d = pd.concat([f, y, bench], axis=1).dropna()
    return float(1 - ((d.iloc[:, 1] - d.iloc[:, 0]) ** 2).sum() / ((d.iloc[:, 1] - d.iloc[:, 2]) ** 2).sum())


# ---------------------------------------------------------------- 货币政策
def policy_monthly(p: pd.DataFrame) -> pd.DataFrame:
    m = p.copy()
    ff = m["fedfunds"].copy()
    d = pd.DataFrame(index=p.index)
    d["ff"] = ff
    # 政策阶段：1982-09 起用官方目标利率（2008-12 起为区间上限）的调整记录；之前用 3 个月平均有效利率代理
    tgt = pd.concat([data.fred("DFEDTAR"), data.fred("DFEDTARU")]).sort_index()
    tgt = tgt[~tgt.index.duplicated(keep="last")]
    d["target"] = tgt.resample("ME").last().reindex(p.index)
    moves = tgt.diff()
    moves = moves[moves.abs() >= 0.1]
    sm = ff.rolling(3).mean()
    pre = (sm - sm.shift(3))
    pre_moves = pre[(pre.abs() >= 0.5) & (pre.index < tgt.index[0])]
    mv = pd.concat([pre_moves, moves.resample("ME").sum().loc[lambda s: s != 0]]).sort_index()
    phase, since, last_dir = [], [], []
    for t0 in p.index:
        past = mv[mv.index <= t0]
        if past.empty or pd.isna(ff.get(t0)):
            phase.append(None); since.append(np.nan); last_dir.append(None); continue
        dirn = "加息" if past.iloc[-1] > 0 else "降息"
        mo = (t0.year - past.index[-1].year) * 12 + t0.month - past.index[-1].month
        phase.append(dirn if mo < 6 else dirn + "后暂停")
        since.append(mo); last_dir.append(dirn)
    d["phase"] = phase
    d["months_since_move"] = since
    d["phase_quality"] = np.where(p.index >= tgt.index[0], "官方目标", "有效利率代理")

    core = data.fred("PCEPILFE"); core.index = core.index + pd.offsets.MonthEnd(0)
    core = core.shift(1, freq="ME")  # 次月月末发布
    d["core_pce"] = (core / core.shift(12) - 1).reindex(p.index) * 100
    d["core_pce_3m"] = ((core / core.shift(3)) ** 4 - 1).reindex(p.index) * 100
    nrou = data.fred("NROU"); nrou.index = nrou.index + pd.offsets.MonthEnd(0)
    nrou = nrou.resample("ME").last().interpolate()
    d["nrou"] = nrou.reindex(p.index)
    d["unrate"] = m["unrate"]
    pi = d["core_pce"].ffill(limit=1); u = d["unrate"].ffill(limit=1)
    d["taylor"] = R_STAR + pi + 0.5 * (pi - 2) + (d["nrou"] - u)
    d["taylor_gap"] = d["taylor"] - ff
    d["real_ff"] = ff - pi
    one = data.fred("DGS1").resample("ME").mean().reindex(p.index)
    dff = data.fred("DFF").resample("ME").mean().reindex(p.index)
    d["mkt_12m"] = 2 * (one - dff)
    d["actual_next12"] = ff.shift(-12) - ff
    d["gs10"] = m["gs10"]; d["dgs2"] = m["dgs2"]; d["tb3ms"] = m["tb3ms"]
    return d


def monetary_forecast_quality(d: pd.DataFrame) -> dict:
    x = d[["mkt_12m", "taylor_gap", "actual_next12"]].dropna()
    x = x[x.index >= "1990"]
    def hit(a, b): return float((np.sign(a) == np.sign(b)).mean())
    big = x[x["actual_next12"].abs() >= 0.5]
    return {
        "市场隐含 vs 实际 相关": float(x["mkt_12m"].corr(x["actual_next12"])),
        "规则缺口 vs 实际 相关": float(x["taylor_gap"].corr(x["actual_next12"])),
        "市场隐含 方向命中(实际变动≥50bp)": hit(big["mkt_12m"], big["actual_next12"]),
        "规则缺口 方向命中(实际变动≥50bp)": hit(big["taylor_gap"], big["actual_next12"]),
        "市场隐含 平均绝对误差(pp)": float((x["mkt_12m"] - x["actual_next12"]).abs().mean()),
        "样本": f"{x.index[0]:%Y-%m}–{x.index[-1]:%Y-%m}",
    }
