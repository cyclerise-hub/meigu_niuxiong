"""数据层：FRED / Yahoo / Shiller，本地缓存，统一成月度面板 + 日频快照。"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
UA = {"User-Agent": "Mozilla/5.0 (regime-research)"}

FRED_SERIES = {
    "GS10": "10年期国债收益率(月均)",
    "TB3MS": "3个月国库券(月均)",
    "BAA": "Moody's Baa 公司债收益率(月均)",
    "UNRATE": "失业率",
    "ICSA": "初请失业金(周)",
    "NFCI": "芝加哥联储金融条件指数(周)",
    "USREC": "NBER 衰退标记",
    "T10Y3M": "10Y-3M 期限利差(日)",
    "BAA10Y": "Baa-10Y 信用利差(日)",
    "BAMLH0A0HYM2": "ICE BofA 高收益债 OAS(日)",
}
YAHOO = {"^GSPC": "S&P 500", "^VIX": "VIX", "RSP": "等权 S&P ETF", "SPY": "市值加权 S&P ETF"}
SHILLER_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv"


def _get(url: str, retries: int = 3) -> bytes:
    for i in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
                return r.read()
        except Exception:
            if i == retries - 1:
                raise
            time.sleep(2 ** i)
    raise RuntimeError(url)


def refresh(verbose: bool = True) -> None:
    """重新下载所有原始数据到 data/。"""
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
    df = pd.read_csv(DATA / "shiller.csv", parse_dates=["Date"]).set_index("Date")
    return df


def monthly_panel() -> pd.DataFrame:
    """月末面板。所有字段对齐为“该月月末时点已可获得”的信息。"""
    spx_d = yahoo("^GSPC")
    me = lambda s: s.resample("ME").last()
    mm = lambda s: s.resample("ME").mean()

    p = pd.DataFrame({"spx": me(spx_d)})
    sh = shiller()
    sh.index = sh.index + pd.offsets.MonthEnd(0)
    # 股息率：Shiller 月度股息 / 月均价，末端缺失前向填充
    dy = (sh["Dividend"] / sh["SP500"]).ffill()
    p["dy"] = dy.reindex(p.index).ffill()
    p["cape"] = sh["PE10"].ffill().reindex(p.index).ffill()
    p["cpi"] = sh["Consumer Price Index"].reindex(p.index).ffill()

    p["gs10"] = fred("GS10").pipe(lambda s: s.set_axis(s.index + pd.offsets.MonthEnd(0)))
    p["tb3"] = fred("TB3MS").pipe(lambda s: s.set_axis(s.index + pd.offsets.MonthEnd(0)))
    p["baa"] = fred("BAA").pipe(lambda s: s.set_axis(s.index + pd.offsets.MonthEnd(0)))
    un = fred("UNRATE").pipe(lambda s: s.set_axis(s.index + pd.offsets.MonthEnd(0)))
    p["unrate"] = un.shift(1, freq="ME").reindex(p.index)  # t 月失业率 t+1 月初发布 → 滞后 1 个月
    p["claims"] = mm(fred("ICSA")).reindex(p.index)
    p["nfci"] = me(fred("NFCI")).reindex(p.index)
    p["usrec"] = fred("USREC").pipe(lambda s: s.set_axis(s.index + pd.offsets.MonthEnd(0))).reindex(p.index)

    p["ret"] = p["spx"].pct_change()
    p["tr"] = p["ret"] + p["dy"].shift(1) / 12           # 近似总回报
    p["cash"] = (p["tb3"].shift(1) / 100 / 12).fillna(0)  # 上月末可锁定的国库券收益
    return p


def daily_snapshot() -> dict[str, pd.Series]:
    out = {k: yahoo(k) for k in YAHOO}
    for sid in ["T10Y3M", "BAA10Y", "BAMLH0A0HYM2", "ICSA", "NFCI", "UNRATE"]:
        out[sid] = fred(sid)
    return out
