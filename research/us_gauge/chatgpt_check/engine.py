"""Independent rebuild of the ChatGPT KAIROS version, from the written rules only. Read-only."""
import sys, numpy as np, pandas as pd
import pathlib; G=str(pathlib.Path(__file__).resolve().parents[3]); sys.path.insert(0,G)
from research.us_gauge import core_slide_data as C
from research.us_gauge.core_slide_data import *
ST='/Users/larazanella/Library/CloudStorage/Dropbox/Tools_In_Construction/data/market_store/'
H='/Users/larazanella/Documents/Codex/2026-12-16/ar/work/decision/herculis/'
rd=lambda n: pd.read_csv(ST+n+'.csv',index_col=0,parse_dates=True).iloc[:,0].dropna()
SEC=['XLB','XLE','XLF','XLI','XLK','XLP','XLU','XLV','XLY']
with read_only_external(): inp=load_inputs()
idx=inp.index[(inp.index>='1993-04-01')&(inp.index<='2026-11-13')]
br=breadth(); v=run_vol.target_weight(inp.eq_ret); live=v.shift(2)
half=np.maximum(live.fillna(0.),.5); full=pd.Series(1.,index=inp.index)
td=thrust_days(deemer_ratio(br.adv,br.dec)); dm=dmas_daily(inp.px).reindex(idx)
rz=rev_zscore(revisions(inp.fy1,inp.fy2,detect_rolls(inp.fy1,inp.fy2),window=63)).reindex(idx)
def intended(cash_d,deep=None):
    s1=states(idx,cash_d,(dm<30) if deep is None else deep,dm,None); w1=to_weights(inp.index,s1)
    ep=f_episodes(inp.index,s1,inp.vix,inp.vix,inp.px,.5,30.)
    wf=floor_weights(inp.index,list(zip(ep.i_entry,ep.i_end)),.5)
    ws=layer(inp.index,shock_episodes(inp.px,w1),half); wb=layer(inp.index,thrust_episodes(inp.px,w1,td),full)
    return pd.concat([s1.reindex(inp.index).ffill()*v,wf.shift(-2),ws.shift(-2),wb.shift(-2)],axis=1).max(axis=1).reindex(idx)
base=intended((dm<45)&(rz<0))
y=rd('FRED_DGS10').reindex(idx.union(rd('FRED_DGS10').index)).ffill().reindex(idx).shift(2)
def ymult(y,hs=(63,126)):
    sd=y.diff().rolling(126).std()
    return .5+sum(( .5-(y-y.shift(h))/(3*sd*np.sqrt(h))).clip(0,1) for h in hs)/(2*len(hs))
ym=ymult(y)
wk=pd.Series(~pd.Index(idx.to_period('W-FRI')).duplicated(),index=idx)
def band(want,review):
    w=(want.to_numpy()*20+1e-9).round()/20; h=np.nan; out=[]
    for x,rv,raw in zip(w,review.to_numpy(),want.to_numpy()):
        if np.isnan(h): h=x
        elif x==0 and raw==0: h=0.
        elif rv and (h==0 or abs(x-h)>=.1-1e-9): h=x
        out.append(h)
    return pd.Series(out,index=want.index)
P=pd.concat({k:rd(k+'.US_TR') for k in SEC+['SPY']},axis=1).reindex(idx)
R=P.pct_change(fill_method=None)
spx=inp.eq_ret.reindex(idx); cash=inp.cash_ret.reindex(idx)
first=pd.Series(~pd.Index(idx.to_period('M')).duplicated(),index=idx)
def ranks():
    out={}
    for d in idx[first&(idx>='1999-01-25')]:
        i=idx.get_loc(d); sc=[]
        for h in (63,126,252):
            X=R.iloc[i-h+1:i+1]; X=X.dropna() if d<pd.Timestamp('2000-02-01') else X
            b=X[SEC].cov().loc[SEC,SEC] if False else X[SEC].apply(lambda s: s.cov(X.SPY))/X.SPY.var()
            c=X[SEC].corrwith(X.SPY); sc+= [b.rank(),c.rank()]
        out[d]=pd.concat(sc,axis=1).mean(axis=1)
    return pd.DataFrame(out).T
RK=ranks()
def picks(k=5): return {d:sorted(SEC,key=lambda s:(round(r[s],9),s))[:k] for d,r in RK.iterrows()}
S126=(1+spx).rolling(126).apply(np.prod,raw=True); B126=(1+cash).rolling(126).apply(np.prod,raw=True)
mkt=(S126>B126).where(first).ffill().fillna(False).astype(bool)
sig=pd.read_csv(H+'direction_switch/results/signals.csv.gz',index_col=0,parse_dates=True)
his=pd.read_csv(H+'daily_comparison/path.csv.gz',index_col=0,parse_dates=True)
SPYR='idx'
def run(tgt,on,pk,cost=.001,start='1999-02-01',delay=1):
    """Decide at close t, trade at close t+delay, drift in between. Cost on every equity order and on the net bill move."""
    ds=idx[idx>=start]; n=len(SEC)+1; h=np.zeros(n); cols=SEC+['EQ']
    rr=np.column_stack([R.loc[ds,SEC].fillna(0),spx.loc[ds]]); cr=cash.loc[ds].to_numpy()
    def tv(d):
        w=np.zeros(n); t=tgt.at[d]
        if on.at[d] and t>0:
            m=[k for k in pk if k<=d][-1] if False else pkd[d]
            for s in m: w[SEC.index(s)]=t/len(m)
        else: w[-1]=t
        return w
    mm=pd.Series({d:i for i,d in enumerate(pk)}).reindex(idx).ffill(); keys=list(pk); 
    pkd={d:pk[keys[int(mm.at[d])]] for d in ds if not np.isnan(mm.at[d])}
    al=[tv(idx[idx.get_loc(ds[0])-1]) if idx[idx.get_loc(ds[0])-1] in pkd else None]
    p0=idx[idx.get_loc(ds[0])-1]; w0=np.zeros(n); w0[-1]=tgt.at[p0]; h=w0; prevT=w0; out=[];fee=[];q=[w0]*delay
    for i,d in enumerate(ds):
        g=1+h@rr[i]+(1-h.sum())*cr[i]; h2=h*(1+rr[i])/g; want=q.pop(0); f=0
        if not np.allclose(want,prevT):
            tr=want-h2; f=cost*(abs(tr).sum()+abs(tr.sum())); h2=want.copy()
        prevT=want; h=h2; out.append(g*(1-f)-1); fee.append(f); q.append(tv(d))
    return pd.Series(out,index=ds),pd.Series(fee,index=ds)
def st(r,a='1999-02-01',b='2026-11-13'):
    r=r.loc[a:b]; e=r-cash.reindex(r.index); w=(1+r).cumprod()
    return e.mean()/e.std()*252**.5, w.iloc[-1]**(252/len(r))-1, (w/np.maximum(w.cummax(),1)-1).min()

T=band(base*ym,wk)          # new model's equity target (= ChatGPT's on every day)
