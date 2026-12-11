"""数据层：FRED / Yahoo / Shiller → 本地缓存 → 月度面板（按发布时滞对齐，当月用日频数据实时补齐）。"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
UA = {"User-Agent": "Mozilla/5.0 (regime-research)"}

FRED_SERIES = [
    # 货币政策
    "FEDFUNDS", "DFF", "DFEDTAR", "DFEDTARU", "DGS1", "DGS2", "GS10", "DGS10", "TB3MS", "DTB3", "DFII10",
    "WALCL", "WTREGEN", "RRPONTSYD", "NROU", "PCEPILFE", "M2SL",
    # 信用
    "BAA", "BAA10Y", "NFCI", "NFCICREDIT", "DRTSCILM",
    # 增长 / 盈利
    "UNRATE", "ICSA", "PERMIT", "AWHMAN", "UMCSENT", "NEWORDER", "CP", "USREC",
    # 通胀
    "CPIAUCSL", "CPILFESL",
]
YAHOO = ["^GSPC", "^VIX", "^VIX3M", "RSP", "SPY"]
SHILLER_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv"

# 发布时滞（月）：t 月数据在 t+lag 月月末前可得
LAG = {"UNRATE": 1, "PERMIT": 1, "AWHMAN": 1, "UMCSENT": 0, "CPIAUCSL": 1, "CPILFESL": 1,
       "NEWORDER": 2, "DRTSCILM": 1, "CP": 3, "USREC": 0}


def _get(url: str, retries: int = 4) -> bytes:
    for i in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return r.read()
        except Exception:
            if i == retries - 1:
                raise
            time.sleep(2 ** i)
    raise RuntimeError(url)


def refresh(verbose: bool = True) -> None:
    DATA.mkdir(exist_ok=True)
    for sid in FRED_SERIES:
        (DATA / f"{sid}.csv").write_bytes(_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"))
        verbose and print("FRED", sid)
    now = int(time.time())
    for sym in YAHOO:
        q = urllib.request.quote(sym)
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{q}?period1=-1325583000&period2={now}&interval=1d"
        (DATA / f"y_{q}.json").write_bytes(_get(url))
        verbose and print("Yahoo", sym)
    (DATA / "shiller.csv").write_bytes(_get(SHILLER_URL))
    verbose and print("Shiller")


def fred(sid: str) -> pd.Series:
    df = pd.read_csv(DATA / f"{sid}.csv")
    df.columns = ["date", sid]
    s = pd.to_numeric(df[sid], errors="coerce")
    s.index = pd.to_datetime(df["date"])
    return s.dropna()


def yahoo(sym: str) -> pd.Series:
    r = json.loads((DATA / f"y_{urllib.request.quote(sym)}.json").read_text())["chart"]["result"][0]
    idx = pd.to_datetime(r["timestamp"], unit="s").normalize()
    s = pd.Series(r["indicators"]["quote"][0]["close"], index=idx, name=sym, dtype="float64")
    return s[~s.index.duplicated(keep="last")].dropna()


def shiller() -> pd.DataFrame:
    return pd.read_csv(DATA / "shiller.csv", parse_dates=["Date"]).set_index("Date")


def _m(s: pd.Series, how: str = "mean", lag: int = 0) -> pd.Series:
    """统一到月末索引；lag 为发布时滞（月）。"""
    x = s.resample("ME").mean() if how == "mean" else s.resample("ME").last()
    return x.shift(lag, freq="ME") if lag else x


def monthly_panel() -> pd.DataFrame:
    spx_d = yahoo("^GSPC")
    p = pd.DataFrame({"spx": spx_d.resample("ME").last()})
    idx = p.index

    sh = shiller(); sh.index = sh.index + pd.offsets.MonthEnd(0)
    p["dy"] = (sh["Dividend"] / sh["SP500"]).ffill().reindex(idx).ffill()
    p["cape"] = sh["PE10"].ffill().reindex(idx).ffill()
    p["real_eps"] = sh["Real Earnings"].shift(3).reindex(idx)  # Shiller 盈利约 3 个月发布滞后

    for sid, how in [("GS10", "mean"), ("TB3MS", "mean"), ("FEDFUNDS", "mean"), ("BAA", "mean")]:
        p[sid.lower()] = _m(fred(sid), how).reindex(idx)
    for sid in ["UNRATE", "PERMIT", "AWHMAN", "UMCSENT", "CPIAUCSL", "CPILFESL", "NEWORDER", "DRTSCILM", "USREC"]:
        s = fred(sid)
        if sid == "DRTSCILM":  # 季度 → 月度前向填充
            s = s.resample("ME").last().ffill(limit=2)
        p[sid.lower()] = _m(s, "last", LAG.get(sid, 0)).reindex(idx)
    p["claims"] = _m(fred("ICSA")).reindex(idx)
    p["nfci"] = _m(fred("NFCI"), "last").reindex(idx)
    p["nfci_credit"] = _m(fred("NFCICREDIT"), "last").reindex(idx)
    p["dgs2"] = _m(fred("DGS2")).reindex(idx)
    p["dff"] = _m(fred("DFF")).reindex(idx)
    p["real10"] = _m(fred("DFII10")).reindex(idx)
    # 联储净流动性 = 总资产 − TGA − 逆回购（十亿美元）
    wk = lambda s: s.resample("W-WED").mean()
    nl = (wk(fred("WALCL")) / 1e3 - wk(fred("WTREGEN")) / 1e3).sub(wk(fred("RRPONTSYD")), fill_value=0)
    p["netliq"] = _m(nl, "last").reindex(idx)

    # ---- 当月实时补齐：月度利率序列尚未发布时，用日频数据月内均值 ----
    last = idx[-1]
    mtd = lambda s: s[s.index >= last.replace(day=1)].mean()
    live = {"gs10": fred("DGS10"), "tb3ms": fred("DTB3"), "fedfunds": fred("DFF")}
    for col, s in live.items():
        if pd.isna(p.at[last, col]):
            p.at[last, col] = mtd(s)
    if pd.isna(p.at[last, "baa"]):
        p.at[last, "baa"] = mtd(fred("BAA10Y")) + p.at[last, "gs10"]

    # ---- 市场结构 ----
    r = np.log(spx_d).diff()
    p["rvol3m"] = (r.rolling(63).std() * np.sqrt(252)).resample("ME").last().reindex(idx)
    vix, vix3m = yahoo("^VIX"), yahoo("^VIX3M")
    p["vix"] = vix.resample("ME").last().reindex(idx)
    p["vix_term"] = (vix / vix3m).dropna().resample("ME").mean().reindex(idx)
    p["ew_rel"] = (yahoo("RSP") / yahoo("SPY")).dropna().resample("ME").last().reindex(idx)

    p["ret"] = p["spx"].pct_change()
    p["tr"] = p["ret"] + p["dy"].shift(1) / 12
    p["cash"] = (p["tb3ms"].shift(1) / 100 / 12).fillna(0)
    return p


def fwd_drawdown(px_d: pd.Series, idx: pd.DatetimeIndex, days: int = 252) -> pd.Series:
    """每个月末：未来 days 个交易日内，最低收盘相对当日收盘的跌幅。数据不足为 NaN。"""
    v = px_d.values; t = px_d.index
    out = pd.Series(np.nan, index=idx)
    for d in idx:
        i = t.searchsorted(d, side="right") - 1
        if i < 0 or i + days >= len(v):
            continue
        out[d] = v[i + 1:i + days + 1].min() / v[i] - 1
    return out
