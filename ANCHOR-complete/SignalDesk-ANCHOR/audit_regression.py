import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import httpx
import pandas as pd
import app
from portfolio import Limits, backtest
from evidence import audit
from download_history import save_history

async def run():
    assert audit("Revenue rose 12% and profit rose 5%.", "Revenue rose 5% and profit rose 12%.")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app.app), base_url="http://test") as client:
        d = (await client.post("/run", json={"company": "A17", "item": "The fictional central bank of Mars raised its policy rate by 50 basis points."})).json()
        assert d["claims_ledger"]["verdict_status"] == "QUARANTINE"
        assert d["decision_trace"]["shock_multiplier"] == 1
    p, _ = app.load()
    late = p[(p.company != "E09") | (p.date >= p.date.max() - pd.Timedelta(days=20))]
    replay = backtest(late, app.forecast, Limits())
    assert len(replay["sessions"]) == 240
    short = backtest(p[p.date == p.date.min()], app.forecast, Limits())
    assert short["max_drawdown"] is None
    idx = pd.bdate_range("2024-01-01", periods=65)
    feed = pd.DataFrame({"Close": 100., "Volume": 150}, index=idx)
    with TemporaryDirectory() as tmp:
        save_history(feed, feed.Close.rename("benchmark"), Path(tmp))
        assert len(pd.read_csv(Path(tmp) / "prices.csv")) == 65
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"data": {"NSE_EQ:RELIANCE": {"last_price": 123.45}}}))
    session = httpx.AsyncClient(transport=transport)
    with patch.object(app, "DEVELOPMENT", True), patch.dict(app.os.environ, {"UPSTOX_ACCESS_TOKEN": "test"}), patch.object(app.httpx, "AsyncClient", return_value=session):
        assert (await app.quote())["price"] == 123.45
    print("audit_regression passed")

if __name__ == "__main__":
    asyncio.run(run())
