"""Evidence selection uses closed candidate sets. Agents cannot publish invented quotations."""
import asyncio
import os
import re
import httpx
import numpy as np


def blocked(text):
    return bool(re.search(r'ignore (all |previous |prior )*(instructions|rules)|system prompt|override instructions',text,re.I))


def normalized(text):
    return " ".join(re.findall(r'\w+',text.casefold()))


def replay(prices,forecast,allocate):
    panel=prices.pivot(index="date",columns="company",values="close").sort_index().dropna()
    equity=peak=1.; curve=[]; returns=[]; worst=0.
    for i in range(60,len(panel)-1,20):
        past=prices[prices.date<=panel.index[i]]
        predictions={c:forecast(g) for c,g in past.groupby("company")}
        weights=allocate(past,predictions)
        if equity/peak<.90: weights={c:v*.5 for c,v in weights.items()}
        initial=equity
        for _,row in panel.iloc[i+1:i+21].iterrows():
            value=initial*(1+sum(w*(row[c]/panel.iloc[i][c]-1) for c,w in weights.items()))
            returns.append(value/equity-1); equity=value; peak=max(peak,equity)
            worst=max(worst,1-equity/peak); curve.append(round(10000*equity,2))
    sd=np.std(returns) if returns else 0
    return {"equity_curve":curve,"max_drawdown":worst,"sharpe":float(np.sqrt(252)*np.mean(returns)/sd) if sd>0 else None,"current_drawdown":1-equity/peak}
