import asyncio
from pathlib import Path
import httpx
import pandas as pd
from app import app
from evidence import audit, policy
from import_market import ingest
import tempfile

async def test():
    assert audit("Profit rose 12%.", "Revenue rose 12%.")
    assert audit("Revenue rose 21%.", "Revenue rose 12%.")
    assert policy("The Reserve Bank of India hiked the repo rate by 0.50 percentage points effective 2025-02-21.") == policy("RBI raised its repo rate by 50 basis points effective 2025-02-21.")
    assert policy("RBI cut its repo rate by 50 bps effective 2025-02-21.") != policy("RBI hiked its repo rate by 50 bps effective 2025-02-21.")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        ingest(Path("demo"), pd.Timestamp("2025-12-31"), root)
        assert (root / "active.txt").exists()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        payload = {"company": "A17", "limits": {"capital": 100000, "company": .12, "sector": .20, "cash": .35, "drawdown": .08}}
        for msg, accept in [
            ("The Reserve Bank of India hiked the repo rate by 0.50 percentage points effective 2025-02-21.", True),
            ("RBI cut its repo rate by 50 bps effective 2025-02-21.", False),
            ("Fraud rumour", False)]:
            r = await client.post("/run", json={**payload, "item": msg}); r.raise_for_status(); d = r.json()
            assert (d["claims_ledger"]["verdict_status"] == "ADMIT") == accept, msg
            assert d["cash"] >= .35 - 1e-7 and max(d["weights"].values(), default=0) <= .12 + 1e-7
            assert all(loss <= .2 * .15 + 1e-7 for loss in d["sector_stress"].values())
            assert d["replay"]["sessions"] and len(d["replay"]["equity_curve"]) == len(d["replay"]["ranked_comparison"]["equity_curve"])
            assert (await client.get("/runs/" + d["id"])).json() == d
        assert (await client.post("/run", json={"company": "A17", "limits": {"cash": 2}})).status_code == 422
        print("verify.py passed")

if __name__ == "__main__":
    asyncio.run(test())
