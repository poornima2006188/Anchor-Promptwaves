"""Publish a validated, immutable pair of normalised organiser inputs via one pointer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

def ingest(source, cutoff, dest, check=False):
    prices=pd.read_csv(source/"prices.csv",dtype={"company":str})
    docs=json.loads((source/"documents.json").read_text(encoding="utf-8"))
    required={"date","company","sector","close","volume","benchmark"}
    if not required<=set(prices):raise ValueError("Missing price columns: "+str(required-set(prices)))
    prices["date"]=pd.to_datetime(prices.date,errors="raise")
    prices=prices[prices.date<=cutoff].copy()
    prices["sector"]=prices.sector.fillna("UNKNOWN")
    if prices.empty or prices.company.isna().any() or prices.duplicated(["date","company"]).any():raise ValueError("Empty prices, missing company or duplicate observation")
    if prices.groupby("date").benchmark.nunique().gt(1).any():raise ValueError("Conflicting benchmark levels")
    for name in ("close","benchmark","volume"):
        values=pd.to_numeric(prices[name],errors="raise")
        if not np.isfinite(values).all() or (values<0).any() or (name!="volume" and (values==0).any()):raise ValueError("Invalid "+name)
    ids=set(); passages=[]; universe=set(prices.company)|{"MARKET"}
    for d in docs:
        if pd.Timestamp(d["date"])>cutoff:continue
        if not d["id"] or d["id"] in ids or not d["text"].strip() or d["company"] not in universe or type(d["trusted"]) is not bool:raise ValueError("Invalid passage: "+str(d.get("id")))
        passages.append(d);ids.add(d["id"])
    csv=prices.sort_values(["date","company"]).to_csv(index=False).encode()
    evidence=json.dumps(passages,sort_keys=True).encode()
    revision=hashlib.sha256(csv+b"\0"+evidence).hexdigest()
    if not check:
        folder=dest/"snapshots"/revision
        folder.mkdir(parents=True,exist_ok=True)
        for path,content in [(folder/"prices.csv",csv),(folder/"documents.json",evidence),(dest/"active.txt",revision.encode())]:
            with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
                f.write(content);tmp=f.name
            os.replace(tmp,path)
    print(f"{len(prices)} price rows, {len(passages)} passages, {len(universe)-1} companies; revision {revision[:12]}")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("--cutoff",type=pd.Timestamp,required=True);p.add_argument("--check",action="store_true")
    args=p.parse_args();ingest(args.source,args.cutoff,Path(__file__).parent/"data",args.check)
