"""Exercise the installed graph through the public API with an older relevant filing."""
import asyncio
from unittest.mock import patch
import tempfile
from pathlib import Path
import shutil,json
import httpx
import app

async def main():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        shutil.copy(app.DATA/"prices.csv",root/"prices.csv")
        docs=[{"id":"filing-p7","company":"A17","date":"2024-01-01","trusted":True,"text":"Inventory obsolescence reduced the carrying value of components."}]
        for i in range(30):
            docs.append(dict(docs[0],id=f"news-{i}",date="2024-03-01",text=f"Sales bulletin number {i}."))
        for label,overrides in [("future",{"date":"2099-01-01"}),("foreign",{"company":"B08"}),("rumour",{"trusted":False})]:
            docs.append(dict(docs[0],id=label,**overrides))
        (root/"documents.json").write_text(json.dumps(docs))
        with patch.object(app,"DATA",root):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app.app),base_url="http://test") as c:
                response=await c.post("/run",json={"company":"A17","question":"What happened to inventory obsolescence?"})
                response.raise_for_status()
                d=response.json()
                assert len(d["judge"]["retrieval_trace"])==8  # 4 openings + 4 reviews
                assert len(d["judge"]["decisions"])==4
                assert any(x.get("id")=="filing-p7" for x in d["opening"])
                assert any(x["evidence_id"]=="filing-p7" for x in d["judge"]["decisions"])
                hits={i for t in d["judge"]["retrieval_trace"] for i in t["hits"]}
                assert hits.isdisjoint({"foreign","future","rumour"})
                assert (await c.get("/runs/"+d["id"])).json()==d
    print("PASS: older relevant filing reached the Judge; eight retrieval traces persisted; all three excluded passages stayed out.")

if __name__=="__main__":asyncio.run(main())
