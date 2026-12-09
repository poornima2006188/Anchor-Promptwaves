from evidence import policy, admissibility_gate, blocked
from portfolio import Limits, allocation, backtest
from debate import debate
from research import normalized, replay
from conformal import conformal_set, compute_scores, make_forecast_card, apply_bounded_delta, MODEL_VERSION
from functools import lru_cache
import hashlib
import time
import json
import os
import sqlite3
import asyncio
from pathlib import Path

import httpx
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from fastapi import FastAPI, HTTPException, Request as HTTPRequest
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

app = FastAPI()
ROOT = Path(__file__).parent
MODE = os.getenv("MARKET_MODE", "demo")
if MODE not in ("demo", "development", "judging"):
    raise RuntimeError(f"MARKET_MODE must be demo, development or judging; got {MODE!r}")
DEVELOPMENT = MODE == "development"
DATA = ROOT / {"demo": "demo", "development": "dev_data", "judging": "data"}[MODE]
RUN_LIMIT_PER_MIN = int(os.getenv("RUN_LIMIT_PER_MIN", "12"))
_run_hits = {}
H = 20


def explainer(company, forecast, thesis, abstain_reasons, risk_reason):
    """Deterministic plain-language explainer."""
    p = forecast.get("probability", 0.5)
    if abstain_reasons:
        base = f"ANCHOR abstains on {company}. Reasons: {'; '.join(abstain_reasons)}."
    else:
        base = f"For {company}, the model estimates a {p:.0%} chance of beating the Nifty 50 benchmark over the next 20 sessions."
    thesis_part = f" Thesis: {thesis[:180]}." if thesis and "Insufficient" not in thesis else ""
    risk_part = f" Portfolio note: {risk_reason}."
    return base + thesis_part + risk_part + " Educational simulation only; not investment advice."


def hash_chain(prev_hash, body):
    """Simple hash chain for audit log."""
    return hashlib.sha256((prev_hash + json.dumps(body, sort_keys=True)).encode()).hexdigest()


def check_rate(client_id):
    """Sliding one-minute window per client. Protects paid LLM calls from abuse."""
    now = time.monotonic()
    recent = [t for t in _run_hits.get(client_id, []) if now - t < 60]
    if len(recent) >= RUN_LIMIT_PER_MIN:
        raise HTTPException(429, "Too many runs. Wait a minute and retry.")
    recent.append(now)
    _run_hits[client_id] = recent


class Request(BaseModel):
    limits: Limits = Field(default_factory=Limits)
    company: str
    question: str = Field(default="",max_length=600)
    item: str = Field(default="", max_length=5000)


def input_dir():
    pointer=DATA/"active.txt"
    if MODE=="judging" and pointer.exists():
        return DATA/"snapshots"/pointer.read_text().strip()
    return DATA

def load():
    source=input_dir()
    prices = pd.read_csv(source / "prices.csv", parse_dates=["date"],dtype={"company":str})
    docs = json.loads((source / "documents.json").read_text(encoding="utf8"))
    return prices.sort_values("date"), docs


def forecast(rows):
    r = rows.copy()
    relative = r.close / r.benchmark
    x = pd.DataFrame({"momentum": relative.pct_change(5), "volatility": r.close.pct_change().rolling(10).std()})
    future = relative.shift(-H) / relative
    y = (future > 1).astype(int)
    def predict(i):
        valid = x.iloc[:max(0,i-H+1)].dropna().index
        prior = (y.loc[valid].sum()+1)/(len(valid)+2)
        if len(valid)<25 or y.loc[valid].nunique()<2 or x.iloc[[i]].isna().any().any():
            return prior, prior
        model = LogisticRegression().fit(x.loc[valid], y.loc[valid])
        return model.predict_proba(x.iloc[[i]])[0,1], prior
    errors, baseline = [], []
    test = []
    cal_p, cal_y = [], []
    for i in range(40, len(r)-H, H):
        p, b = predict(i)
        if i >= int(.75*len(r)):
            use = bool(errors and sum(errors)<sum(baseline))
            test.append((str(r.date.iloc[i].date()), float(((p if use else b)-y.iloc[i])**2), float((b-y.iloc[i])**2)))
            continue
        if i+H >= int(.75*len(r)):
            continue
        errors.append((p-y.iloc[i])**2)
        baseline.append((b-y.iloc[i])**2)
        cal_p.append(p)
        cal_y.append(int(y.iloc[i]))
    p, b = predict(len(r)-1)
    use_model = bool(errors and sum(errors)<sum(baseline))
    scores = compute_scores(np.array(cal_y), np.array(cal_p)) if cal_y else np.array([])
    return {
        "probability": float(p if use_model else b),
        "horizon_sessions": H,
        "validation_windows": len(errors),
        "test_windows": len(test),
        "test_dates": [v[0] for v in test],
        "test_brier": sum(v[1] for v in test)/len(test) if test else None,
        "test_baseline_brier": sum(v[2] for v in test)/len(test) if test else None,
        "candidate_brier": sum(errors)/len(errors) if errors else None,
        "baseline_brier": sum(baseline)/len(baseline) if baseline else None,
        "raw_scores": scores.tolist(),
        "scores_n": len(scores)
    }


@lru_cache(maxsize=4)
def market_analysis(stamp, config):
    rules = Limits(**json.loads(config))
    prices, _ = load()
    raw = {c: forecast(rows) for c, rows in prices.groupby("company")}
    # Pool scores across all companies
    pooled = []
    for f in raw.values():
        pooled.extend(f.get("raw_scores", []))
    pooled = np.array(pooled) if pooled else np.array([])
    forecasts = {}
    for c, f in raw.items():
        pred_set, conf_abstain, conf_reason = conformal_set(f["probability"], pooled)
        f["pred_set"] = sorted(pred_set)
        f["conformal_abstain"] = conf_abstain
        f["conformal_reason"] = conf_reason
        forecasts[c] = f
    weights, _, method = allocation(prices, forecasts, rules)
    return forecasts, backtest(prices, forecast, rules), weights, method


@app.get("/profile")
def profile():
    return {"mode":MODE}


@app.get("/")
def home():
    return FileResponse(ROOT/"frontend/index.html")


@app.get("/companies")
def companies():
    return sorted(load()[0].company.unique().tolist())


@app.get("/runs/{run_id}")
def saved(run_id: str):
    with sqlite3.connect(DATA/"runs.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, body TEXT, prev_hash TEXT, this_hash TEXT)")
        row = db.execute("SELECT body FROM runs WHERE id=?", (run_id,)).fetchone()
    if not row:
        raise HTTPException(404)
    return json.loads(row[0])


@app.post("/run")
async def run(req: Request, request: HTTPRequest):
    import uuid
    check_rate(request.client.host if request.client else "anon")
    # Lock limits in judging mode
    if MODE == "judging":
        req.limits = Limits()
    prices,docs=load()
    groups=dict(tuple(prices.groupby("company")))
    if req.company not in groups: raise HTTPException(404,"Unknown company")
    cutoff=prices.date.max()
    evidence=[d for d in docs if d["company"] in (req.company,"MARKET") and pd.Timestamp(d["date"])<=cutoff and d["trusted"] is True]
    item=req.item.strip()
    started=time.monotonic()
    safe=[d for d in evidence if not blocked(d["text"])]
    # Use ANCHOR-style gate
    event = policy(item)
    verdict_status, verdict_msg = admissibility_gate(item, safe, cutoff=cutoff) if item else ("no new item", "")
    matches = [d for d in safe if item and ((not d.get("event") and normalized(item)==normalized(d["text"])) or (event and d.get("event") and policy(d["text"])==event))]
    admitted = matches if verdict_status == "ADMIT" else []
    direction = 0
    if event and verdict_status == "ADMIT" and not admitted:
        # Use parsed direction from policy()
        pol = policy(item)
        direction = pol[4] if pol else 0
        admitted = [{"id": "injected-policy", "text": item, "trusted": True, "event": "rate_hike" if direction > 0 else "rate_cut", "company": "MARKET", "date": str(cutoff.date())}]
    verdict = verdict_msg if item else "no new item"
    pool=[d for d in safe if not d.get("shock_only") and d not in admitted]
    recent=sorted(pool,key=lambda d:d["date"],reverse=True)
    ordered=[]; seen=set()
    for doc in [*admitted,*recent]:
        if doc is None:continue
        key=(doc["company"],doc["date"],normalized(doc["text"]))
        if key in seen:continue
        ordered.append(doc);seen.add(key)

    g=groups[req.company]
    ordered.append({"id":"price-window-"+req.company,"text":f"Across {len(g)} observed sessions, closing price moved from {g.close.iloc[0]:.2f} to {g.close.iloc[-1]:.2f}; benchmark moved from {g.benchmark.iloc[0]:.2f} to {g.benchmark.iloc[-1]:.2f}.","date":str(cutoff.date()),"company":req.company})
    roles,opening,replies,judge,engine=await debate(ordered,req.question)
    retrieved={ident for step in judge["retrieval_trace"] for ident in step["hits"]}
    ordered=[d for d in ordered if d["id"] in retrieved or d in admitted]
    stat=(input_dir()/"prices.csv").stat()
    forecasts,history,base,method=await asyncio.to_thread(market_analysis,(str(DATA),stat.st_ino,stat.st_size,stat.st_mtime_ns),json.dumps(req.limits.model_dump(),sort_keys=True))
    scale=.5 if (history["current_drawdown"] or 0)>=req.limits.drawdown else 1.
    # Shock only from verified admitted policy events with correct direction
    shock_events = [d for d in admitted if d.get("event") in ("rate_hike", "rate_cut")]
    shock = bool(shock_events)
    shock_dir = 1 if any(d.get("event") == "rate_hike" for d in shock_events) else (-1 if shock_events else 0)
    # Scale equity only for hikes (direction > 0); cuts do not automatically reduce
    equity_scale = 0.75 if (shock and shock_dir > 0) else 1.0
    weights = {c: v * scale * equity_scale for c, v in base.items()}
    sectors=prices.groupby("company").sector.last().to_dict()

    # Improved stress tests
    equity_weight = sum(weights.values())
    sector_stress = {str(sector): .15 * sum(weights.get(c, 0) for c in rows.company.unique()) for sector, rows in prices.groupby("sector")}
    market_stress = 0.15 * equity_weight          # 15% broad market drop
    rate_stress = 0.08 * equity_weight if shock else 0.04 * equity_weight  # policy rate shock proxy

    # Abstention per company (deep copy so we don't mutate cache)
    import copy
    forecasts = {c: copy.deepcopy(f) for c, f in forecasts.items()}
    # Independence scoped to this company's evidence only
    from evidence import independent_clusters
    n_ind = independent_clusters([d for d in ordered if d.get("company") in (req.company, "MARKET")])
    severity = judge.get("red_team", {}).get("severity", "low")
    company_abstain = {}
    # Trusted, cut-off-compliant evidence for every company, not only the requested one.
    pool_all = [d for d in docs if d["trusted"] is True and pd.Timestamp(d["date"]) <= cutoff and not blocked(d["text"])]
    for c, f in forecasts.items():
        reasons = []
        # Independence is scored per company, so one company's thin evidence cannot block the others.
        n_c = independent_clusters([d for d in pool_all if d.get("company") in (c, "MARKET")])
        if n_c < 2:
            reasons.append("fewer than two independent source clusters")
        if severity == "high" and c == req.company:
            reasons.append("Red Team flagged material or conflicting evidence")
        if f.get("conformal_abstain"):
            reasons.append(f.get("conformal_reason") or "conformal set not singleton")
        if abs(f.get("probability", 0.5) - 0.5) < 0.08:
            reasons.append("probability near 0.5")
        company_abstain[c] = (bool(reasons), reasons)
        if reasons:
            f["abstain"] = True
            f["abstain_reasons"] = reasons
            f["probability"] = 0.5
    # Zero weights of abstaining names
    weights = {c: (0.0 if company_abstain.get(c, (False,))[0] else w) for c, w in weights.items()}

    # Explainer
    thesis = judge.get("argument", "")
    risk_reason = "Verified rate hike: reduce equity exposure by one quarter." if shock else "Standard exposure rules applied."
    this_abstain, this_reasons = company_abstain.get(req.company, (False, []))
    explanation_text = explainer(req.company, forecasts.get(req.company, {}), thesis, this_reasons if this_abstain else [], risk_reason)

    explanations = {}
    for c, prediction in forecasts.items():
        w = weights.get(c, 0)
        sector_weight = sum(v for name, v in base.items() if sectors.get(name) == sectors.get(c))
        if prediction.get("abstain"):
            reason = "Abstaining: " + "; ".join(prediction.get("abstain_reasons", []))
        elif prediction["probability"] <= .5:
            reason = "Forecast did not clear the 50% eligibility threshold."
        elif base.get(c, 0) >= req.limits.company - 1e-6:
            reason = "The company cap binds."
        elif sector_weight >= req.limits.sector - 1e-6:
            reason = "Its sector reached the exposure cap."
        elif sum(base.values()) >= 1 - req.limits.cash - 1e-6:
            reason = "The minimum cash reserve binds."
        else:
            reason = method + " using forecast edge, volatility and cross-company covariance."
        explanations[c] = f"₹{w*req.limits.capital:,.0f}. {reason}" + (" Drawdown overlay reduced exposure." if scale < 1 else "") + (" Verified policy shock reduced equity exposure." if shock else "")

    result = {
        "id": uuid.uuid4().hex,
        "company": req.company,
        "cutoff": str(cutoff.date()),
        "question": req.question,
        "item": item,
        "verdict": verdict,
        "engine": engine,
        "mode": MODE,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "replay": history,
        "replay_note": "Unconstrained baseline allocation. Live portfolio applies abstention and conformal gating.",
        "previous_weights": {c: v * scale for c, v in base.items()},
        "risk_reason": risk_reason,
        "roles": roles,
        "opening": opening,
        "rebuttals": replies,
        "judge": judge,
        "evidence": ordered,
        "forecasts": forecasts,
        "explanations": explanations,
        "explainer": explanation_text,
        "abstain": this_abstain,
        "abstain_reasons": this_reasons if this_abstain else [],
        "method": method,
        "limits": req.limits.model_dump(),
        "sector_stress": sector_stress,
        "market_stress_15pct": market_stress,
        "rate_stress": rate_stress,
        "weights": weights,
        "cash": 1 - sum(weights.values()),
        "stress_loss_if_equities_drop_10pct": .1 * sum(weights.values()),
        "disclosure": "Educational simulation only. Not investment advice. All positions are virtual paper trades. Forecasts are calibrated probabilities that may abstain on thin or conflicting evidence. AI-assisted; verify sources. Data as of cutoff."
    }
    tested=[f for f in forecasts.values() if f["test_windows"]]
    count=sum(f["test_windows"] for f in tested)
    dates=sorted({dt for f in tested for dt in f["test_dates"]})
    result["evaluation"]={"resolved_company_windows":count,"distinct_dates":dates,
        "pooled_brier":sum(f["test_windows"]*f["test_brier"] for f in tested)/count if count else None,
        "pooled_baseline":sum(f["test_windows"]*f["test_baseline_brier"] for f in tested)/count if count else None}
    result["decision_trace"] = {
        "portfolio_inputs":["forecast probability","return covariance","risk limits","drawdown"],
        "shock_evidence":[d["id"] for d in admitted],"shock_multiplier":.75 if shock else 1.,
        "research_use":"Reviewed textual claims inform the thesis. Only verified policy bulletins influence the equity overlay.",
        "red_team_flags": judge.get("red_team_flags", []),
        "note": "Agent performance logged in retrieval_trace and red_team fields."
    }
    result["claims_ledger"] = {
        "admitted": [d.get("id") for d in admitted],
        "verdict_status": verdict_status if item else "none",
        "engine": engine,
        "independent_clusters": n_ind,
        "red_team_severity": judge.get("red_team", {}).get("severity", "low")
    }
    # ForecastCards with conformal sets
    as_of = str(cutoff.date())
    snap_hash = hashlib.sha256((input_dir()/"prices.csv").read_bytes()).hexdigest()[:12]
    cards = {}
    for c, f in forecasts.items():
        event_type = shock_events[0].get("event") if shock_events else None
        p_adj, delta = apply_bounded_delta(
            f["probability"], event_type,
            admitted[0].get("date") if admitted else as_of,
            str(cutoff.date())
        )
        pred_set = set(f.get("pred_set", ["UP", "DOWN"]))
        ca, reasons = company_abstain.get(c, (False, []))
        cards[c] = make_forecast_card(
            c, p_adj, pred_set, ca, "; ".join(reasons),
            as_of, "ok", snap_hash, [d.get("id") for d in admitted], delta
        )
    result["forecast_cards"] = cards
    result["model_version"] = MODEL_VERSION
    # Hash chain
    prev = "genesis"
    with sqlite3.connect(DATA/"runs.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, body TEXT, prev_hash TEXT, this_hash TEXT)")
        db.execute("BEGIN IMMEDIATE")  # serialise concurrent runs so the chain cannot fork
        row = db.execute("SELECT this_hash FROM runs ORDER BY rowid DESC LIMIT 1").fetchone()
        if row:
            prev = row[0]
        this_hash = hash_chain(prev, result)
        result["audit_hash"] = this_hash
        result["prev_hash"] = prev
        db.execute("INSERT INTO runs VALUES (?,?,?,?)", (result["id"], json.dumps(result), prev, this_hash))
    return result


@app.get("/runs/verify/chain")
def verify_chain():
    """Recompute every hash in the ledger and report the first break, if any."""
    with sqlite3.connect(DATA/"runs.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, body TEXT, prev_hash TEXT, this_hash TEXT)")
        rows = db.execute("SELECT id, body, prev_hash, this_hash FROM runs ORDER BY rowid").fetchall()
    prev = "genesis"
    for run_id, body, stored_prev, stored_hash in rows:
        body_obj = json.loads(body)
        body_obj.pop("audit_hash", None)
        body_obj.pop("prev_hash", None)
        if stored_prev != prev or hash_chain(prev, body_obj) != stored_hash:
            return {"runs": len(rows), "valid": False, "broken_at": run_id}
        prev = stored_hash
    return {"runs": len(rows), "valid": True, "broken_at": None}


@app.get("/market/history")
def history():
    if not DEVELOPMENT:
        return {"enabled":False}
    if not (DATA/"prices.csv").exists():
        raise HTTPException(503,"Run download_history.py first")
    prices,_=load()
    return {"enabled":True,"rows":prices[["date","close","volume"]].to_dict("records")}


@app.get("/market/quote")
async def quote():
    from datetime import datetime, timezone
    if not DEVELOPMENT:
        raise HTTPException(403,"External quotes disabled in judging mode")
    token=os.getenv("UPSTOX_ACCESS_TOKEN")
    if not token:
        raise HTTPException(503,"Set UPSTOX_ACCESS_TOKEN and restart the server")
    try:
        async with httpx.AsyncClient(timeout=8) as client:
            response=await client.get("https://api.upstox.com/v3/market-quote/ltp",
                params={"instrument_key":"NSE_EQ|INE002A01018"},
                headers={"Authorization":"Bearer "+token})
            response.raise_for_status()
            item=next(iter(response.json()["data"].values()))
            return {"price":float(item["last_price"]), "retrieved":datetime.now(timezone.utc).isoformat()}
    except (httpx.HTTPError,KeyError,StopIteration,TypeError,ValueError):
        raise HTTPException(502,"Quote unavailable. Check Upstox token, access and connectivity.")
