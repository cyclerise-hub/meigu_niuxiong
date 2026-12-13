"""Research cache downloader; no synthetic observations or implicit source changes."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
import io
import json
import os
import time
import pandas as pd
from regime import data

def get(url):
    with urlopen(Request(url, headers=data.UA), timeout=25) as r:
        return r.read()

def validate_csv(raw, col):
    df = pd.read_csv(io.BytesIO(raw))
    if len(df.columns) != 2 or df.columns[1] != col:
        raise ValueError(f"{col}: invalid CSV columns")
    valid = pd.to_numeric(df[col], errors="coerce").notna()
    if not valid.any():
        raise ValueError(f"{col}: empty observations")
    dates = pd.to_datetime(df.loc[valid, df.columns[0]], errors="raise")
    return str(dates.min().date()), str(dates.max().date()), int(valid.sum())

def validate_yahoo(raw):
    obj = json.loads(raw)["chart"]["result"][0]
    if not obj["timestamp"] or not any(v is not None for v in obj["indicators"]["quote"][0]["close"]):
        raise ValueError("empty Yahoo observations")
    dates = pd.to_datetime(obj["timestamp"], unit="s")
    return str(dates.min().date()), str(dates.max().date()), len(dates)

def validate_shiller(raw):
    df = pd.read_csv(io.BytesIO(raw))
    required = {"Date", "SP500", "Dividend", "PE10", "Earnings", "Real Earnings"}
    if not required.issubset(df.columns):
        raise ValueError("Shiller schema mismatch")
    dates = pd.to_datetime(df["Date"])
    return str(dates.min().date()), str(dates.max().date()), len(df)

def official_api(sid):
    key = os.environ.get("FRED_API_KEY")
    if not key:
        raise ValueError("FRED_API_KEY not configured")
    url = "https://api.stlouisfed.org/fred/series/observations?" + urlencode(
        {"series_id":sid,"api_key":key,"file_type":"json","limit":100000})
    obj = json.loads(get(url))
    rows = obj["observations"]
    if obj.get("count", len(rows)) > len(rows):
        raise ValueError("FRED API response truncated")
    return pd.DataFrame({"observation_date":[r["date"] for r in rows], sid:[r["value"] for r in rows]}).to_csv(index=False).encode()

def fetch(job):
    name, file, sources, validate = job
    path = data.DATA / file
    errors = []
    if path.exists():
        try:
            stats = validate(path.read_bytes())
            return dict(name=name, file=file, source="validated_cache", start=stats[0], end=stats[1], rows=stats[2])
        except Exception as e:
            errors.append("cache:"+type(e).__name__)
    for source, fn in sources:
        for attempt in range(2):
            try:
                raw = fn()
                stats = validate(raw)
                tmp = path.with_suffix(path.suffix+".tmp")
                tmp.write_bytes(raw)
                tmp.replace(path)
                return dict(name=name, file=file, source=source, start=stats[0], end=stats[1], rows=stats[2])
            except Exception as e:
                # Do not log request URLs or API keys.
                errors.append(source+":"+type(e).__name__)
                if attempt == 0:
                    time.sleep(2)
    return dict(name=name, file=file, error="; ".join(errors))

def main():
    data.DATA.mkdir(exist_ok=True)
    jobs = []
    for sid in data.FRED_SERIES:
        sources = [("FRED CSV", lambda sid=sid: get("https://fred.stlouisfed.org/graph/fredgraph.csv?id="+sid))]
        if os.environ.get("FRED_API_KEY"):
            sources.append(("FRED official API", lambda sid=sid: official_api(sid)))
        jobs.append((sid,sid+".csv",sources,lambda raw,sid=sid:validate_csv(raw,sid)))
    now = int(time.time())
    for sym in data.YAHOO:
        q = quote(sym)
        sources = [(host,lambda host=host,q=q:get(f"https://{host}/v8/finance/chart/{q}?period1=-1325583000&period2={now}&interval=1d"))
                   for host in ("query1.finance.yahoo.com","query2.finance.yahoo.com")]
        jobs.append((sym,"y_"+q+".json",sources,validate_yahoo))
    jobs.append(("Shiller","shiller.csv",[("Shiller repository",lambda:get(data.SHILLER_URL))],validate_shiller))
    manifest=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for f in as_completed([pool.submit(fetch,j) for j in jobs]):
            row=f.result()
            manifest.append(row)
            print(json.dumps(row,ensure_ascii=False),flush=True)
    report=Path("output/v4_research")
    report.mkdir(parents=True,exist_ok=True)
    (report/"data_manifest.json").write_text(json.dumps({"asof":datetime.now(timezone.utc).isoformat(),"series":sorted(manifest,key=lambda x:x["name"])},indent=2))
    failures=[x["name"] for x in manifest if "error" in x]
    if failures:
        raise SystemExit("Required data unavailable: "+", ".join(failures))

if __name__=="__main__":
    main()
