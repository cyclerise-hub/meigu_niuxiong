"""事后标注（ground truth）：经典 20% 规则划分牛/熊，仅用于评估，不进入信号。"""
from __future__ import annotations

import pandas as pd


def bull_bear_phases(px: pd.Series, thr: float = 0.20) -> tuple[pd.Series, pd.DataFrame]:
    """收盘价自前高回撤 ≥thr 即熊市（起点追溯到前高），自熊市低点反弹 ≥thr 即新牛市（起点追溯到低点）。

    返回 (逐日 'bull'/'bear' 序列, 熊市列表 DataFrame)。
    """
    v, idx = px.values, px.index
    state, ext_i = "bull", 0          # ext = 当前阶段的极值点（牛市里是高点，熊市里是低点）
    turns = []                        # (位置, 新状态)
    for i in range(1, len(v)):
        if state == "bull":
            if v[i] > v[ext_i]:
                ext_i = i
            elif v[i] <= v[ext_i] * (1 - thr):
                turns.append((ext_i, "bear")); state, ext_i = "bear", i
        else:
            if v[i] < v[ext_i]:
                ext_i = i
            elif v[i] >= v[ext_i] * (1 + thr):
                turns.append((ext_i, "bull")); state, ext_i = "bull", i

    lab = pd.Series("bull", index=idx)
    for k, (pos, st) in enumerate(turns):
        end = turns[k + 1][0] if k + 1 < len(turns) else len(v)
        lab.iloc[pos:end] = st

    bears = []
    for k, (pos, st) in enumerate(turns):
        if st != "bear":
            continue
        tr = turns[k + 1][0] if k + 1 < len(turns) else None
        trough_i = tr if tr is not None else pos + int(px.iloc[pos:].values.argmin())
        bears.append({
            "peak": idx[pos], "trough": idx[trough_i],
            "depth": v[trough_i] / v[pos] - 1,
            "days": (idx[trough_i] - idx[pos]).days,
            "ongoing": tr is None,
        })
    # 合并：前一熊市低点后 <6 个月又跌入熊市 → 视为同一轮（如 2000-02、2007-09）
    merged = []
    for b in bears:
        if merged and (b["peak"] - merged[-1]["trough"]).days < 183:
            m = merged[-1]
            if px.loc[b["trough"]] < px.loc[m["trough"]]:
                m["trough"] = b["trough"]
            m["depth"] = px.loc[m["trough"]] / px.loc[m["peak"]] - 1
            m["days"] = (m["trough"] - m["peak"]).days
            m["ongoing"] = b["ongoing"]
            lab.loc[m["peak"]:m["trough"]] = "bear"
        else:
            merged.append(dict(b))
    return lab, pd.DataFrame(merged)
