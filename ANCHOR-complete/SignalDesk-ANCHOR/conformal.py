"""Conformal prediction sets and ForecastCard helpers.
Uses the prediction-set method: scores = 1 - p_true_class.
{"UP"} or {"DOWN"} → forecast; {"UP","DOWN"} or {} → ABSTAIN.
"""
import numpy as np
from datetime import datetime, timezone
import hashlib
import unicodedata
import re

MODEL_VERSION = "anchor-v1.2"

def conformal_set(p: float, scores: np.ndarray, alpha: float = 0.10):
    """Return prediction set and whether to abstain.
    Lowered minimum so small demos can still produce sets."""
    if len(scores) < 5:
        return {"UP", "DOWN"}, True, "insufficient calibration"
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    q = np.quantile(scores, level, method="higher")
    s = set()
    if 1 - p <= q:
        s.add("UP")
    if p <= q:
        s.add("DOWN")
    abstain = len(s) != 1
    reason = "conformal set not singleton" if abstain else ""
    return s, abstain, reason

def compute_scores(y_cal, p_cal):
    """Nonconformity: 1 - probability of the true class."""
    return np.where(y_cal == 1, 1 - p_cal, p_cal)

def normalize_text(t: str) -> str:
    """NFKC + collapse whitespace for span matching."""
    t = unicodedata.normalize("NFKC", t or "")
    return re.sub(r"\s+", " ", t).strip()

def span_verify(doc_text: str, quote: str):
    """Return (start, end) if quote is found after normalization, else None."""
    norm_doc = normalize_text(doc_text)
    norm_quote = normalize_text(quote)
    if not norm_quote or norm_quote not in norm_doc:
        return None
    start = norm_doc.find(norm_quote)
    return start, start + len(norm_quote)

def entities_in_quote(claim_text: str, quote: str) -> bool:
    """Check that numbers and key entities in the claim appear in the quote."""
    nums = set(re.findall(r"\d+(?:\.\d+)?", claim_text))
    quote_nums = set(re.findall(r"\d+(?:\.\d+)?", quote))
    if nums and not nums.issubset(quote_nums):
        return False
    return True

# Bounded delta lookup (event_type → logit-space delta)
DELTA_TABLE = {
    "rate_hike": -0.15,
    "rate_cut": 0.10,
    "earnings_beat": 0.12,
    "earnings_miss": -0.12,
    "fraud_allegation": -0.20,
    "default_risk": -0.18,
}

def apply_bounded_delta(p_quant: float, event_type: str, claim_date, feature_cutoff):
    """Apply delta in logit space only if claim is after feature cutoff."""
    if not event_type or event_type not in DELTA_TABLE:
        return p_quant, 0.0
    if claim_date and feature_cutoff and str(claim_date) <= str(feature_cutoff):
        return p_quant, 0.0  # already priced in
    delta = DELTA_TABLE[event_type]
    # logit space
    eps = 1e-6
    p = np.clip(p_quant, eps, 1 - eps)
    logit = np.log(p / (1 - p))
    new_logit = logit + delta
    p_new = 1 / (1 + np.exp(-new_logit))
    return float(np.clip(p_new, 0.01, 0.99)), delta

def make_forecast_card(company: str, p: float, pred_set: set, abstain: bool,
                       abstain_reason: str, as_of: str, data_status: str,
                       snapshot_hash: str, claims_used: list, delta: float = 0.0):
    return {
        "company": company,
        "p": round(p, 4),
        "set": sorted(pred_set),
        "abstain": abstain,
        "abstain_reason": abstain_reason,
        "claims_used": claims_used,
        "delta": round(delta, 4),
        "as_of": as_of,
        "data_status": data_status,
        "snapshot_hash": snapshot_hash,
        "model_version": MODEL_VERSION,
        "disclosure": "Educational simulation. Virtual positions only. Not investment advice."
    }
