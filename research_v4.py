"""Run experimental V4 alongside the unchanged V3 baseline.
Usage: python research_v4.py (cached data); refresh with python run.py --refresh first.
Outputs are separate from production dashboard.
"""
from pathlib import Path
import pandas as pd
from regime import data, cycles as C, three as T, v4, backtest

def main():
    p = data.monthly_panel()
    q = C.eps_quarterly()
    eli, _ = C.eli(p)
    fc = C.eps_forecast(q, eli)
    pol = C.policy_monthly(p)
    x = T.inputs(p, pol, q)
    s, _ = T.scores(x)
    baseline = T.monthly(p, fc, x, s)
    # Optional inputs must be available as-of the index, supplied by a verified
    # ingestion pipeline. No fabricated consensus or futures data.
    optional = {}
    out, parts = v4.research_panel(p, q, pol, x, baseline, optional)
    path = Path("output") / "v4_research"
    path.mkdir(parents=True, exist_ok=True)
    out.to_csv(path / "panel.csv", index_label="month")
    parts.to_csv(path / "components.csv", index_label="month")
    # Exclude incomplete current month from historical evaluation.
    completed = p.index < pd.Timestamp.now(tz="UTC").tz_localize(None).normalize().replace(day=1)
    px = p.loc[completed, "spx"]
    stats = backtest.compare(out["stage"], baseline["判定"], px)
    stats.to_csv(path / "comparison.csv", index=False)
    print(out.tail(3).to_string())
    print("Experimental only; coverage and missing data are explicit.")

if __name__ == "__main__":
    main()
