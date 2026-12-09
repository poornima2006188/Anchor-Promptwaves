import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from pydantic import BaseModel, Field, field_validator

class Limits(BaseModel):
    capital: float = Field(100000, gt=0, le=1e10)
    company: float = Field(0.10, gt=0, le=1)   # suggested 10%
    sector: float = Field(0.25, gt=0, le=1)    # suggested 25%
    cash: float = Field(0.20, ge=0, le=1)      # suggested 20% floor
    drawdown: float = Field(0.10, gt=0, le=1)

    @field_validator("company", "sector", "cash", "drawdown")
    @classmethod
    def clamp(cls, v):
        return float(np.clip(v, 0.0, 1.0))

def allocation(prices,forecasts,rules):
    names=sorted(forecasts)
    panel=prices.pivot(index="date",columns="company",values="close").reindex(columns=names)
    eligible=panel.tail(61).notna().sum().ge(11) & panel.iloc[-1].notna()
    names=eligible.index[eligible].tolist()
    if not names:return {},{},"Insufficient eligible history; retained cash."
    returns=panel[names].tail(61).ffill().pct_change(fill_method=None).dropna()
    sectors=prices.groupby("company").sector.last().reindex(names).fillna("UNKNOWN")
    p=np.array([forecasts[n]["probability"] for n in names])
    masks=[(sectors==s).to_numpy(dtype=float) for s in sectors.unique()]
    matrix=np.vstack([np.ones(len(names)),*masks])
    caps=np.array([1-rules.cash,*([rules.sector]*len(masks))])
    ranked=np.zeros(len(names))
    for i in np.argsort(-p,kind="stable"):
        if p[i]>.5:
            ranked[i]=max(0,min(rules.company,min((caps-matrix@ranked)[matrix[:,i]>0])))
    def mapping(w):return {n:float(v) for n,v in zip(names,w) if v>1e-9}
    if len(returns)<10:return {},mapping(ranked),"Insufficient aligned history; retained cash."
    cov=LedoitWolf().fit(returns.to_numpy()).covariance_*252
    # Probability edge scaled by observed annual volatility is a score, not a return forecast.
    signal=(2*p-1)*np.sqrt(np.diag(cov))
    fit=minimize(lambda w: 3*w@cov@w-signal@w,ranked,jac=lambda w:6*cov@w-signal,
        bounds=[(0,rules.company if prob>.5 else 0) for prob in p],
        constraints=[dict(type="ineq",fun=lambda w:caps-matrix@w,jac=lambda w:-matrix)],
        method="SLSQP",options={"ftol":1e-11})
    w=fit.x
    valid=fit.success and np.isfinite(w).all() and (matrix@w<=caps+1e-7).all()
    return mapping(w if valid else np.zeros(len(names))),mapping(ranked),"Covariance optimisation" if valid else "Solver fallback to cash"

def backtest(prices,forecast,rules):
    panel=prices.pivot(index="date",columns="company",values="close").sort_index()
    marks=panel.ffill()
    previous=[{},{}];turnover=[0.,0.]
    curves=[[rules.capital],[rules.capital]];peaks=[rules.capital]*2
    for i in range(60,len(panel)-1,20):
        past=prices[prices.date<=panel.index[i]]
        forecasts={c:forecast(g) for c,g in past.groupby("company")}
        strategies=allocation(past,forecasts,rules)[:2]
        for j,weights in enumerate(strategies):
            start=curves[j][-1]
            scale=.5 if 1-start/peaks[j]>=rules.drawdown else 1.
            target={c:w*scale for c,w in weights.items()}
            turnover[j]+=sum(abs(target.get(c,0)-previous[j].get(c,0)) for c in set(target)|set(previous[j]))
            for _,row in marks.iloc[i+1:i+21].iterrows():
                value=start*(1+scale*sum(w*(row[c]/panel.iloc[i][c]-1) for c,w in weights.items()))
                curves[j].append(value);peaks[j]=max(peaks[j],value)
            previous[j]={c:w*row[c]/marks.iloc[i][c]*start/value for c,w in target.items()}
    def metrics(values,traded):
        v=np.array(values);r=np.diff(v)/v[:-1];dd=1-v/np.maximum.accumulate(v)
        return dict(status="evaluated" if len(r) else "insufficient_history",traded_equity_multiple=traded,
                    estimated_cost_drag_10bps=traded*.001,equity_curve=v.tolist(),total_return=v[-1]/v[0]-1 if len(r) else None,max_drawdown=float(max(dd)) if len(r) else None,current_drawdown=dd[-1] if len(r) else None,
                    sharpe=float(np.sqrt(252)*r.mean()/r.std()) if len(r)>1 and r.std()>0 else None)
    return {**metrics(curves[0],turnover[0]),"ranked_comparison":metrics(curves[1],turnover[1]),"sessions":[str(d.date()) for d in panel.index[60:]]}
