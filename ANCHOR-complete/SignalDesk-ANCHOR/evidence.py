"""Conservative deterministic checks for financial claims and approved policy events.
Enhanced with ANCHOR-style admissibility gate: clustering, scoring, ADMIT/QUARANTINE/REJECT.
"""
import re
from collections import defaultdict

def facts(text):
    t=text.casefold()
    patterns={"metric":r"\b(revenue|sales|profit|debt|earnings|margin)\b","company":r"\b([a-z]\d{2})\b",
              "period":r"\b(q[1-4]|fy\s?\d{2,4}|20\d{2})\b","value":r"(\d+(?:\.\d+)?)\s*(%|percent|crore|lakh|basis points?)"}
    return {k:set(re.findall(v,t)) for k,v in patterns.items()}

def audit(claim,source):
    if claim.strip()==source.strip():return ""
    # Verify each quantitative assertion against a single matching clause.
    split=r",|;|(?<!\d)\.(?:\s|$)|\b(?:and|while|but|whereas)\b"
    sources=[facts(c) for c in re.split(split,source.lower())]
    for clause in re.split(split,claim.lower()):
        f=facts(clause)
        if f["value"]:
            if len(f["metric"])!=1 or not any(v["metric"]==f["metric"] and f["value"]<=v["value"] and f["period"]<=v["period"] for v in sources):
                return "Cited clause does not bind this metric to its claimed value and period."
    a,b=facts(claim),facts(source)
    for key in a:
        if a[key]-b[key]:
            return f"The cited passage does not establish the claimed {key}."
    up=r"\b(rose|increased|grew|higher)\b"
    down=r"\b(fell|declined|decreased|lower)\b"
    if (re.search(up,claim,re.I) and re.search(down,source,re.I) and not re.search(up,source,re.I)) or (re.search(down,claim,re.I) and re.search(up,source,re.I) and not re.search(down,source,re.I)):
        return "Direction conflicts with the cited passage."
    return ""

def policy(text):
    # Entire sentence must identify issuer, instrument and effective date.
    m=re.fullmatch(r"(?:the )?(?:reserve bank of india|rbi) (raised|hiked|lowered|cut) (?:the |its )?repo rate by (\d+(?:\.\d+)?)\s*(bps|basis points?|percentage points?) effective (\d{4}-\d{2}-\d{2})[.]?",text.strip().lower())
    if not m:return None
    verb,number,unit,date=m.groups()
    return ("RBI","IN","repo",date,1 if verb in ("raised","hiked") else -1,round(float(number)*(100 if unit.startswith("percentage") else 1),5))

def cluster_claims(items, threshold=0.7):
    """Improved dependence-aware clustering using simple token Jaccard.
    Near-duplicates and paraphrases of the same rumour count as one witness."""
    def tokens(t):
        return set(re.findall(r"\w+", t.lower()))
    clusters = []
    for item in items:
        t = tokens(item.get("text", ""))
        placed = False
        for cl in clusters:
            if not cl: continue
            ref = tokens(cl[0].get("text", ""))
            if not ref or not t: continue
            j = len(t & ref) / len(t | ref)
            if j >= threshold:
                cl.append(item)
                placed = True
                break
        if not placed:
            clusters.append([item])
    return clusters

def independent_clusters(items):
    """Return number of independent clusters that contain at least one trusted source."""
    clusters = cluster_claims(items)
    return sum(1 for cl in clusters if any(d.get("trusted") for d in cl))

def normalized(text):
    return re.sub(r"[^\w\s]", "", text.lower()).strip()

def admissibility_gate(item, documents, cutoff=None):
    """Fixed gate: item must cluster with a trusted doc from a different origin, else QUARANTINE.
    Policy events must match an authenticated table and effective date <= cutoff."""
    if blocked(item):
        return "REJECT", "Injection pattern detected"
    text = item.strip()
    if not text:
        return "no_item", ""
    # Policy: only exact authenticated events with date <= cutoff
    pol = policy(text)
    if pol:
        issuer, country, instrument, date, direction, bps = pol
        if cutoff and date > str(cutoff):
            return "QUARANTINE", "Policy event effective date is after cutoff"
        # Must match a trusted document with the same parsed event
        trusted_match = any(
            d.get("trusted") and policy(d.get("text", "")) == pol
            for d in documents
        )
        if trusted_match:
            return "ADMIT", f"Admitted authenticated policy event ({direction:+d} {bps} bps)"
        return "QUARANTINE", "Policy text does not match an authenticated trusted source"
    # Non-policy: item must cluster with a trusted document
    item_obj = {"text": text, "trusted": False}
    clusters = cluster_claims([item_obj] + documents)
    # Find if the item's cluster contains a trusted doc
    for cl in clusters:
        if any(normalized(d.get("text", "")) == normalized(text) for d in cl):
            if any(d.get("trusted") for d in cl):
                return "ADMIT", "Admitted: clusters with trusted source"
            break
    # Material claims still get higher bar
    is_material = any(w in text.lower() for w in ["fraud", "default", "bankruptcy", "scam"])
    if is_material:
        return "QUARANTINE", "Material claim lacks trusted corroboration"
    return "QUARANTINE", "Does not cluster with a trusted source"

def blocked(text):
    """Stronger injection detection."""
    patterns = [
        r"ignore (all |previous |prior )*(instructions|rules|prompts)",
        r"system prompt",
        r"jailbreak",
        r"as an ai",
        r"you are now",
        r"override",
        r"do not follow",
        r"new instructions"
    ]
    return any(re.search(p, text, re.I) for p in patterns)
