"""三周期牛熊判定：经济与盈利周期 × 货币与流动性周期 × 市场风险偏好（+ 估值脆弱度、价格确认）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data
from .cycles import ez, earnings_signal, bear_phases

Z_TH = 0.5          # 周期分数 ≤ −0.5 为逆风，≥ +0.5 为顺风
VAL_TH = 0.15       # 估值收益率差处于扩展窗口历史最低 15% → 估值脆弱
FILL = 3            # 发布滞后：成分最多前向填充 3 个月

# (周期, 列名, 中文名, 方向, 单位, 说明)
COMPONENTS = [
    ("货币与流动性", "real_ff", "实际联邦基金利率", -1, "pp", "联邦基金 − 核心 PCE 同比；越高越紧"),
    ("货币与流动性", "d_gs10_12", "10 年期国债 12 个月变化", -1, "pp", "长端利率上行压估值（r_f 渠道）"),
    ("货币与流动性", "curve", "10Y − 3M 期限利差", +1, "pp", "倒挂 = 政策过紧"),
    ("货币与流动性", "realm2", "实际 M2 同比", +1, "%", "M2 同比 − CPI 同比；数量维度的流动性"),
    ("市场风险偏好", "nfci", "芝加哥联储金融条件指数", -1, "", "越高越紧；0 = 历史平均"),
    ("市场风险偏好", "d_nfci6", "金融条件 6 个月变化", -1, "", "收紧方向"),
    ("市场风险偏好", "d_spread6", "Baa − 10Y 信用利差 6 个月变化", -1, "pp", "利差走阔 = 风险偏好下降（ERP 上升）"),
    ("市场风险偏好", "rvol", "S&P 3 个月已实现波动率", -1, "", "年化"),
]
SIGNAL_LABEL = {
    "经济与盈利": {1: "顺风", -1: "逆风"},
    "货币与流动性": {1: "宽松", 0: "中性", -1: "紧缩"},
    "市场风险偏好": {1: "偏好上升", 0: "中性", -1: "避险"},
}


def inputs(p: pd.DataFrame, pol: pd.DataFrame, q: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=p.index)
    X["real_ff"] = pol["real_ff"]
    X["d_gs10_12"] = p["gs10"] - p["gs10"].shift(12)
    X["curve"] = p["gs10"] - p["tb3ms"]
    m2 = data.fred("M2SL"); m2.index = m2.index + pd.offsets.MonthEnd(0)
    m2 = m2.shift(1, freq="ME").reindex(p.index)  # 次月发布
    cpi = p["cpiaucsl"]
    X["realm2"] = (m2 / m2.shift(12) - 1) * 100 - (cpi / cpi.shift(12) - 1) * 100
    X["nfci"] = p["nfci"]
    X["d_nfci6"] = p["nfci"] - p["nfci"].shift(6)
    spread = p["baa"] - p["gs10"]
    X["spread"] = spread
    X["d_spread6"] = spread - spread.shift(6)
    X["rvol"] = p["rvol3m"]
    # 估值：CAPE 收益率 − 实际 10 年期（核心 CPI 近似）；只用作脆弱度，不进周期分数
    core = p["cpilfesl"]; pi = (core / core.shift(12) - 1) * 100
    X["real10"] = p["gs10"] - pi
    X["cape_yield_gap"] = 100 / p["cape"] - X["real10"]
    eps_m = q.set_index("avail")["eps"]; eps_m = eps_m[~eps_m.index.duplicated(keep="last")].reindex(p.index, method="ffill")
    X["pe"] = p["spx"] / eps_m
    X["erp_ttm"] = 100 / X["pe"] - X["real10"]
    return X.ffill(limit=FILL)


def pct_rank_expanding(s: pd.Series, min_hist: int = 120) -> pd.Series:
    out = pd.Series(np.nan, index=s.index); vals = s.values
    for i in range(len(s)):
        h = vals[:i + 1]; h = h[~np.isnan(h)]
        if len(h) > min_hist and not np.isnan(vals[i]):
            out.iloc[i] = (h[:-1] < vals[i]).mean()
    return out


def scores(X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    Z = pd.DataFrame(index=X.index)
    for cyc, col, _, sgn, _, _ in COMPONENTS:
        Z[col] = sgn * ez(X[col])
    S = pd.DataFrame(index=X.index)
    for cyc in ["货币与流动性", "市场风险偏好"]:
        cols = [c[1] for c in COMPONENTS if c[0] == cyc]
        S[cyc] = Z[cols].mean(axis=1, skipna=False)
    S["估值分位"] = pct_rank_expanding(X["cape_yield_gap"])
    return S, Z


def phase(z: pd.Series, names: tuple[str, str, str, str]) -> pd.Series:
    """level × 6 个月方向 → 四阶段；names = (高位且上升, 高位回落, 低位且下降, 低位修复)。"""
    dz = z - z.shift(6)
    out = np.where(z.isna() | dz.isna(), None,
                   np.where(z >= 0, np.where(dz > 0, names[0], names[1]), np.where(dz <= 0, names[2], names[3])))
    return pd.Series(out, index=z.index)


def sig(z: pd.Series) -> pd.Series:
    return pd.Series(np.where(z.isna(), np.nan, np.where(z <= -Z_TH, -1, np.where(z >= Z_TH, 1, 0))), index=z.index)


def verdict_label(neg: int, fragile: bool) -> str:
    if neg == 0:
        return "牛市"
    if neg == 1:
        return "熊市风险" if fragile else "牛市（有逆风）"
    return "熊市"


VERDICT_ORDER = ["牛市", "牛市（有逆风）", "熊市风险", "熊市"]
VERDICT_RULES = f"""三个周期各给出顺风 / 中性 / 逆风：
  经济与盈利：盈利信号为扩张或复苏 → 顺风；见顶或收缩 → 逆风（EPS 增速 g 与领先指数预测的 4 个季度后增速 f4）
  货币与流动性：4 项成分 z 分等权（实际联邦基金、10 年期 12 个月变化、期限利差、实际 M2）；≤ −{Z_TH} 紧缩（逆风），≥ +{Z_TH} 宽松
  市场风险偏好：4 项成分 z 分等权（金融条件水平与 6 个月变化、信用利差 6 个月变化、已实现波动率）；≤ −{Z_TH} 避险（逆风），≥ +{Z_TH} 偏好上升
估值脆弱：CAPE 收益率 − 实际 10 年期 处于历史最低 {int(VAL_TH*100)}%（只放大风险，不单独构成逆风）
判定：0 项逆风 → 牛市；1 项逆风 → 牛市（有逆风），若同时估值脆弱 → 熊市风险；≥2 项逆风 → 熊市
价格确认：距历史高点 ≤ −20% 技术性熊市；收盘低于 10 个月均线 调整中；否则趋势向上"""


def monthly(p, fc, X, S) -> pd.DataFrame:
    fm = fc.set_index("avail")[["g", "f4"]]
    fm = fm[~fm.index.duplicated(keep="last")].reindex(p.index, method="ffill")
    v = pd.DataFrame(index=p.index)
    v["g"], v["f4"] = fm["g"], fm["f4"]
    v["盈利信号"] = [earnings_signal(a, b) for a, b in zip(v["g"], v["f4"])]
    v["E"] = v["盈利信号"].map({"扩张": 1, "复苏": 1, "见顶": -1, "收缩": -1})
    v["Mz"], v["Rz"], v["估值分位"] = S["货币与流动性"], S["市场风险偏好"], S["估值分位"]
    v["M"], v["R"] = sig(v["Mz"]), sig(v["Rz"])
    v["货币阶段"] = phase(v["Mz"], ("宽松加码", "宽松退坡", "紧缩加码", "紧缩缓和"))
    v["风险偏好阶段"] = phase(v["Rz"], ("偏好上升", "高位回落", "避险加剧", "避险修复"))
    ok = v[["E", "M", "R"]].notna().all(axis=1)
    v["逆风数"] = (v[["E", "M", "R"]] == -1).sum(axis=1).where(ok)
    v["估值脆弱"] = (v["估值分位"] <= VAL_TH)
    v["判定"] = [verdict_label(int(n), bool(f)) if not np.isnan(n) else None for n, f in zip(v["逆风数"], v["估值脆弱"])]
    sma10 = p["spx"].rolling(10).mean()
    dd = p["spx"] / p["spx"].cummax() - 1
    v["回撤"] = dd
    v["价格状态"] = np.where(dd <= -0.2, "技术性熊市", np.where(p["spx"] < sma10, "调整中", "趋势向上"))
    return v


def combined(verdict: str, price: str) -> str:
    table = {
        "牛市": {"趋势向上": "牛市", "调整中": "牛市中的调整", "技术性熊市": "技术性熊市（三周期未确认）"},
        "牛市（有逆风）": {"趋势向上": "牛市（有逆风）", "调整中": "牛市（有逆风）中的调整", "技术性熊市": "熊市（价格先行）"},
        "熊市风险": {"趋势向上": "熊市风险上升（价格尚未确认）", "调整中": "熊市风险上升", "技术性熊市": "熊市"},
        "熊市": {"趋势向上": "熊市（价格背离，可能已在筑底）", "调整中": "熊市", "技术性熊市": "熊市"},
    }
    return table[verdict][price]


def component_shock(X: pd.DataFrame, col: str, dz_cycle: float, n: int) -> float:
    """周期分数下降 dz_cycle 需要该成分单独变动多少原始单位（其他成分不变）。"""
    s = X[col].dropna()
    return dz_cycle * n * s.std()
