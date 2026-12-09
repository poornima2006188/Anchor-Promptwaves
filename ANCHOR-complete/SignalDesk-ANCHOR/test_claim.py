"""Exercise the hosted-agent contract locally using controlled provider responses."""
import asyncio
import os
import httpx
from unittest.mock import patch
from debate import debate

class Provider:
    async def __aenter__(self):return self
    async def __aexit__(self,*args):pass
    async def post(self,url,headers,json):
        import json as codec
        is_review='audit the exact target' in json['messages'][0]['content']
        reply={'verdict':'supported','id':'p1','reason':'Reviewer accepted.'} if is_review else {'id':'p1','claim':'Profit rose 12%.'}
        return httpx.Response(200,request=httpx.Request('POST',url),json={'choices':[{'message':{'content':codec.dumps(reply)}}]})

async def main():
    with patch.dict(os.environ,{'LLM_MODEL':'test','LLM_API_KEY':'test'}),patch('debate.httpx.AsyncClient',return_value=Provider()):
        _,claims,reviews,judge,_=await debate([{'id':'p1','company':'A17','date':'2024-01-01','text':'Revenue rose 12%.'}],question='revenue')
    assert all(c['argument']=='Profit rose 12%.' for c in claims)
    assert all('metric' in r['argument'] for r in reviews)
    assert all(d['decision']=='withheld' for d in judge['decisions'])
    print('Revenue/profit challenge passed through all three reviews and Judge.')

if __name__=='__main__':asyncio.run(main())
