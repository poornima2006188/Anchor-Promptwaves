"""Regression tests for the audit fixes: per-company abstention, ledger tamper detection,
span/number checks in the Judge, and run rate limiting."""
import asyncio, json, shutil, sqlite3, tempfile
from pathlib import Path
from unittest.mock import patch
import httpx
import app
from debate import decide

def client():
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app.app), base_url="http://test")

async def per_company_abstention():
    async with client() as c:
        d = (await c.post("/run", json={"company": "A17", "item": ""})).json()
    b08 = d["forecasts"]["B08"]["abstain_reasons"]
    assert not any("independent" in r for r in b08), b08
    print("per-company independence: B08 is not blocked by A17's evidence")

async def ledger_tamper_detected():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("prices.csv", "documents.json"):
            shutil.copy(app.DATA / name, root / name)
        with patch.object(app, "DATA", root):
            async with client() as c:
                await c.post("/run", json={"company": "A17", "item": ""})
                await c.post("/run", json={"company": "B08", "item": ""})
                assert (await c.get("/runs/verify/chain")).json()["valid"] is True
                with sqlite3.connect(root / "runs.sqlite") as db:
                    body = json.loads(db.execute("SELECT body FROM runs ORDER BY rowid LIMIT 1").fetchone()[0])
                    body["verdict"] = "tampered"
                    db.execute("UPDATE runs SET body=? WHERE rowid=(SELECT MIN(rowid) FROM runs)", (json.dumps(body),))
                result = (await c.get("/runs/verify/chain")).json()
                assert result["valid"] is False and result["broken_at"], result
    print("ledger: tampering is detected and located")

async def judge_withholds_wrong_numbers():
    source = {"id": "src-1", "company": "A17", "date": "2024-01-01", "trusted": True,
              "text": "Sales rose compared with the previous quarter."}
    claim = {"role": "Bull", "claim_id": "bull", "id": "src-1", "quote": source["text"],
             "argument": "Sales rose 99% compared with the previous quarter."}
    judge = decide([source], [claim], [{"role": "Bear", "target_claim_id": "bull", "target_claim": claim["argument"], "verdict": "supported_as_quoted", "argument": "ok"}])
    assert judge["decisions"][0]["decision"] == "withheld", judge
    print("judge: a claim whose numbers are absent from the quote is withheld")

async def rate_limit():
    with patch.object(app, "RUN_LIMIT_PER_MIN", 2), patch.dict(app._run_hits, {}, clear=True):
        async with client() as c:
            codes = [(await c.post("/run", json={"company": "A17", "item": ""})).status_code for _ in range(3)]
    assert codes == [200, 200, 429], codes
    print("rate limit: third run in a minute returns 429")

async def main():
    await per_company_abstention()
    await ledger_tamper_detected()
    await judge_withholds_wrong_numbers()
    await rate_limit()
    print("test_integrity passed")

if __name__ == "__main__":
    asyncio.run(main())
