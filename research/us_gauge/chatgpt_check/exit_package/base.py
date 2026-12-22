"""Package data into my own engine (research/us_gauge functions + my run()). No code from the package is used here."""
import sys, glob, numpy as np, pandas as pd
G=str(__import__('pathlib').Path(__file__).resolve().parents[4]); sys.path.insert(0,G)
from research.us_gauge import core_slide_data as C
from research.us_gauge.core_slide_data import *
D=__import__('os').environ['KAIROS_PKG'].rstrip('/')+'/'
rdz=lambda f: pd.read_csv(D+f+'.csv.gz',index_col=0,parse_dates=True,float_precision='round_trip')
tm,mk=rdz('timing'),rdz('market'); SEC=['XLB','XLE','XLF','XLI','XLK','XLP','XLU','XLV','XLY']; END='2026-12-15'
def signals(tm,mk,lagE=0):
    X={}; ix=tm.index; idx=ix[ix>='1993-04-01']; px,eq=tm.spx_index,tm.total_return_proxy; vix=tm.fear_ratio*30
    v=run_vol.target_weight(eq); live=v.shift(2); half=np.maximum(live.fillna(0.),.5); full=pd.Series(1.,index=ix)
    td=ix[tm.breadth_crossing==1]; dm=dmas_daily(px).reindex(idx)
    f1,f2=tm.fy1_index.shift(lagE),tm.fy2_index.shift(lagE)
    rz=rev_zscore(revisions(f1,f2,detect_rolls(f1,f2),window=63)).reindex(idx); neg=rz<0
    def intended(e):
        s1=states(idx,neg&((dm<45)|e),neg&((dm<30)|e),dm,None); w1=to_weights(ix,s1)
        ep=f_episodes(ix,s1,vix,vix,px,.5,30.); wf=floor_weights(ix,list(zip(ep.i_entry,ep.i_end)),.5)
        ws=layer(ix,shock_episodes(px,w1),half); wb=layer(ix,thrust_episodes(px,w1,td),full)
        return pd.concat([s1.reindex(ix).ffill()*v,wf.shift(-2),ws.shift(-2),wb.shift(-2)],axis=1).max(axis=1).reindex(idx)
    y=mk.us10_lag2; sd=y.diff().rolling(126).std(); ym=.5+sum((.5-(y-y.shift(h))/(3*sd*np.sqrt(h))).clip(0,1) for h in (63,126))/4
    wk=pd.Series(~pd.Index(idx.to_period('W-FRI')).duplicated(),index=idx)
    return dict(idx=idx,rz=rz,dm=dm,neg=neg,intended=intended,ym=ym.reindex(idx),wk=wk)
def E(s,n=21,h=63,t=0.): return s['neg']&(s['rz'].diff(h)<0)&(s['rz'].rolling(n).mean()<t)
def rule(s,k):
    return {'C':pd.Series(False,index=s['idx']),'D':s['neg']&(s['rz'].diff(63)<0),'G21':E(s)}[k]
def band(want,review,start='1998-12-22'):
    want=want.loc[start:]; w=(want.to_numpy()*20).round()/20; h=0.; out=[]
    for x,rv,raw in zip(w,review.reindex(want.index).to_numpy(),want.to_numpy()):
        if raw==0: h=0.
        elif rv and ((h==0)!=(x==0) or abs(x-h)>=.1-1e-9): h=x
        out.append(h)
    return pd.Series(out,index=want.index)
def target(s,e): return band(s['intended'](e)*s['ym'],s['wk'])
di=mk.index[mk.index>='1998-12-22']; F=SEC+['SPY']; Rm=mk.loc[di,F].pct_change(fill_method=None); cash=mk.cash_ret.loc[di]
def monthly(): 
    q=pd.Series(~pd.Index(di.to_period('M')).duplicated(),index=di); return di[q]
def ranks():
    o={}
    for d in monthly():
        i=di.get_loc(d)
        if i<126: continue
        sc=[]
        for h in (63,126,252):
            X=Rm.iloc[max(1,i-h+1):i+1]; sc+=[(X[SEC].apply(lambda c:c.cov(X.SPY))/X.SPY.var()).rank(),X[SEC].corrwith(X.SPY).rank()]
        o[d]=pd.concat(sc,axis=1).mean(axis=1)
    return pd.DataFrame(o).T
RK=ranks()
def picks(k=5): return {d:sorted(SEC,key=lambda s:(round(r[s],11),s))[:k] for d,r in RK.iterrows()}
def screen(T,mh=126,reb=.10,fall=.20,mn=.02,market=True,recov=True,lk=126):
    a=mk.SPY.loc[di]; S=a/a.shift(mh); B=(1+cash).rolling(mh).apply(np.prod,raw=True)
    p=mk.px; rb=((p/p.rolling(lk).min()-1)/reb).clip(0,1); dd=((1-p/p.rolling(252).max()).rolling(lk).max()/fall).clip(0,1)
    M=pd.Series(~pd.Index(di.to_period('M')).duplicated(),index=di); hold=lambda x: x.reindex(di).where(M).ffill()
    mp=hold((S>B+1e-10).astype(float)).fillna(0)>0; share=1-hold(rb)*hold(dd) if recov else pd.Series(1.,index=di)
    g=np.exp(-.5*(RK-1)); mx=(g.max(axis=1)/g.sum(axis=1)).clip(upper=.3).reindex(di).ffill()
    return ((mp if market else mx.notna())&(T*share*mx>=mn-1e-12)).reindex(di).fillna(False)
def run(T,on,pk,cost=.001,delay=1,start=None):
    ds=di if start is None else di[di>=start]; rr=Rm.loc[ds,F].fillna(0).to_numpy(); cr=cash.loc[ds].to_numpy(); keys=pd.Series(pk).reindex(di).ffill().loc[ds]
    t=T.loc[ds].to_numpy(); o=on.loc[ds].to_numpy(); W=np.zeros((len(ds),10))
    for i in range(len(ds)):
        if o[i] and t[i]>0:
            for s in keys.iloc[i]: W[i,SEC.index(s)]=t[i]/len(keys.iloc[i])
        else: W[i,-1]=t[i]
    h=np.zeros(10); prev=np.zeros(10); out=[]; fee=[]; n=[]
    for i in range(len(ds)):
        g=1+h@rr[i]+(1-h.sum())*cr[i]; h=h*(1+rr[i])/g; f=0.; k=0
        if i>=delay and not np.allclose(W[i-delay],prev):
            tr=W[i-delay]-h; net=tr.sum(); f=cost*(abs(tr).sum()+abs(net)); k=(abs(tr)>1e-9).sum()+(abs(net)>1e-9); h=W[i-delay].copy(); prev=h.copy()
        out.append(g*(1-f)-1); fee.append(f); n.append(k)
    return pd.DataFrame({'net':out,'fee':fee,'n':n},index=ds)
def sh(r):
    e=r-cash.reindex(r.index); return e.mean()/e.std()*252**.5
def st(r):
    w=(1+r).cumprod().to_numpy(); return sh(r), w[-1]**(252/len(r))-1, (w/np.maximum(np.maximum.accumulate(w),1)-1).min()
