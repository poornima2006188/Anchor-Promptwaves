"""Check configured providers locally. Credentials are never displayed."""
import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import app
from debate import debate
from download_history import download,save_history

async def run():
    failures=[]
    if os.getenv("LLM_MODEL") and os.getenv("LLM_API_KEY"):
        try:
            docs=app.load()[1][:3]
            _,_,_,judge,engine=await debate(docs)
            if engine!="Hosted agents":raise ValueError("partial provider response")
            print("LLM: authenticated debate returned",len(judge["decisions"]),"decisions")
        except Exception as exc:failures.append("LLM: "+type(exc).__name__)
    else:failures.append("LLM: missing LLM_MODEL or LLM_API_KEY")
    if os.getenv("UPSTOX_ACCESS_TOKEN"):
        try:
            app.DEVELOPMENT=True
            print("Upstox quote:",await app.quote())
        except Exception as exc:failures.append("Upstox: "+type(exc).__name__)
    else:failures.append("Upstox: missing UPSTOX_ACCESS_TOKEN")
    try:
        stock=download("RELIANCE.NS")[["Close","Volume"]]
        benchmark=download("^NSEI")["Close"].rename("benchmark")
        with TemporaryDirectory() as tmp:save_history(stock,benchmark,Path(tmp))
    except (Exception,SystemExit) as exc:failures.append("yfinance: "+type(exc).__name__)
    for msg in failures:print(msg)
    return bool(failures)
if __name__=="__main__":raise SystemExit(asyncio.run(run()))
