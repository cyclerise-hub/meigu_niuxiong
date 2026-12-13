"""V4 evaluation helpers. No parameter tuning on the test period."""
import numpy as np
import pandas as pd

def outcomes(close, horizon=6):
    """Completed monthly observations only; forward loss from entry and path drawdown."""
    close = close.dropna().sort_index()
    result = pd.DataFrame(index=close.index, columns=["return", "entry_drawdown", "path_drawdown", "new_bear"], dtype=float)
    past_peak = close.cummax()
    for i in range(len(close)-horizon):
        path = close.iloc[i:i+horizon+1]
        entry = path.iloc[0]
        if entry <= 0:
            continue
        dd = path / path.cummax() - 1
        entry_dd = path.min()/entry-1
        # New crossing of 20% drawdown vs all-time high; exclude already deep drawdowns.
        was_bear = entry / past_peak.iloc[i] - 1 <= -.2
        peaks = path.cummax().clip(lower=past_peak.iloc[i])
        new_bear = np.nan if was_bear else float((path.iloc[1:]/peaks.iloc[1:]-1 <= -.2).any())
        result.iloc[i] = [path.iloc[-1]/entry-1, entry_dd, dd.min(), new_bear]
    return result

def summarize(labels, close, horizons=(3,6,12)):
    rows = []
    for h in horizons:
        y = outcomes(close, h).join(labels.rename("stage"))
        y = y.dropna(subset=["return", "stage"])
        for stage, group in y.groupby("stage"):
            # Distinct episodes are counted on full label sequence, not group subsets.
            episode = labels.ne(labels.shift()).cumsum().reindex(group.index)
            rows.append(dict(horizon=h, stage=stage, months=len(group),
                             episodes=episode.nunique(), mean_return=group["return"].mean(),
                             median_entry_drawdown=group["entry_drawdown"].median(),
                             mean_path_drawdown=group["path_drawdown"].mean(),
                             eligible_new_bear=group["new_bear"].count(),
                             new_bear_rate=group["new_bear"].mean()))
    return pd.DataFrame(rows)

def compare(v4, v3, close, cutoff="2003-01-01"):
    """Descriptive split; not a true untouched holdout if design used full history."""
    ix = v4.index.intersection(v3.index).intersection(close.index)
    ix = ix[v4.loc[ix].notna() & v3.loc[ix].notna() & v4.loc[ix].ne("数据不足")]
    result = []
    for name, mask in [("early", ix < pd.Timestamp(cutoff)), ("late", ix >= pd.Timestamp(cutoff))]:
        for model, labels in [("V3", v3), ("V4", v4)]:
            # Restrict outcome prices to the split so returns cannot cross the boundary.
            px = close.loc[close.index < cutoff] if name == "early" else close.loc[close.index >= cutoff]
            stats = summarize(labels.reindex(ix[mask]), px)
            stats["model"], stats["period"] = model, name
            result.append(stats)
    return pd.concat(result, ignore_index=True)
