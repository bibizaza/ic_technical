from base import *
s=signals(tm,mk); T={k:target(s,rule(s,k)) for k in ('C','D','G21')}; pk=picks(); no=pd.Series(False,index=di)
A={}
for k in T:
    A[k+' sectors']=run(T[k],screen(T[k]),pk); A[k+' SPY only']=run(T[k],no,pk)
pd.to_pickle((T,A,s['rz'],{k:screen(T[k]) for k in T}),__import__('os').environ.get('TMPDIR','/tmp')+'/one.pkl')
A['SPY']=pd.DataFrame({'net':Rm.SPY.fillna(0),'fee':0.,'n':0})
P={'99-26':lambda r:r.loc['1999-02-01':],'99-19':lambda r:r.loc['1999-02-01':'2019'],'no2020':lambda r:r.loc['1999-02-01':][lambda q:q.index.year!=2020],'20-26':lambda r:r.loc['2020':],'21-26':lambda r:r.loc['2021-01-04':],'21-25':lambda r:r.loc['2021-01-04':'2025']}
for n,a in A.items(): print(f'{n:13s}',' | '.join('%s %.3f %.1f%% %.1f%%'%((p,)+tuple(x*m for x,m in zip(st(f(a.net)),(1,100,100)))) for p,f in P.items()),'| cost bp %.1f orders %d'%(a.fee.loc['1999-02-01':].mean()*252e4,a.n.loc['1999-02-01':].sum()))
print('sectors on share of days',{k:round(float(screen(T[k]).loc['1999-02-01':].mean()),2) for k in T})
# inputs vs my own store
from research.us_gauge.data import load_inputs
from research.us_gauge import core_slide_data as C
with C.read_only_external(): inp=C.load_inputs()
j=tm.index.intersection(inp.index); q=lambda a,b:(a.reindex(j).pct_change()-b.reindex(j).pct_change()).abs()
print('my store ends',inp.index[-1].date())
for a,b in (('spx_index','px'),('fy1_index','fy1'),('fy2_index','fy2')): d=q(tm[a],inp[b]).dropna(); print(a,'max daily change diff',d.max(),'days>1e-6',int((d>1e-6).sum()),list(d[d>1e-6].index[-5:].date))
for a,b,c in (('fear_ratio','vix',30),('total_return_proxy','eq_ret',1)): d=(tm[a]*c-inp[b].reindex(tm.index)).loc[j].abs().dropna(); print(a,'max diff',d.max(),'days>1e-6',int((d>1e-6).sum()),list(d[d>1e-6].index[-5:].date))
