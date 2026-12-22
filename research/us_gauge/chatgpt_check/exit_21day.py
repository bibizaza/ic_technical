"""The '21-day exit' rule, own code: extra exit when z<0, z lower than 63 sessions ago, and the 21-day mean of z <0."""
from forecast_original import *
z63,zm=rz.diff(63),rz.rolling(21).mean(); neg=rz<0
def tgt(extra,size=ym,review=wk): return band(intended(neg&((dm<45)|extra),neg&((dm<30)|extra))*size,review)
no=pd.Series(False,index=idx); yes=pd.Series(True,index=idx); one=pd.Series(1.,index=idx); pk=picks(5)
E21=neg&(z63<0)&(zm<0); EN=neg&(z63<0)
for n,e in (('Core',no),('Confirmed',E21)):
    a=tgt(e).loc[his.index.intersection(idx)]; print('target days different from ChatGPT',n,int(((a-his['IC_'+n+'_target'].reindex(a.index)).abs()>1e-6).sum()),'of',len(a))
def line(n,r): print(f'{n:46s} 99-26 %.3f  99-19 %.3f  20-26 %.3f  no2023 %.3f'%(st(r)[0],st(r,b='2019-12-31')[0],st(r,'2020-01-02')[0],(lambda q:q.mean()/q.std()*252**.5)((r-cash.reindex(r.index)).loc['2020':][lambda s:s.index.year!=2023])),flush=True)
def ci(a,b,lo,B=63,n=3000):
    k=cash.reindex(a.loc[lo:].index).to_numpy(); A=a.loc[lo:].to_numpy()-k; Z=b.loc[lo:].to_numpy()-k; m=len(A); g=np.random.default_rng(3); q=[]
    for _ in range(n): i=((g.integers(0,m,m//B+1)[:,None]+np.arange(B))%m).ravel()[:m]; q.append((A[i].mean()/A[i].std()-Z[i].mean()/Z[i].std())*252**.5)
    return np.quantile(q,[.025,.975]).round(2)
S={'original switch':sw(fc()),'switch, no older obs':sw(fc(0)),'switch, 30y rolling':sw(fc(None,360)),'switch, penalty 0.1':sw(fc(lam=.1))}
for lab,sz,rv,on in [('LIVE daily KAIROS',one,yes,no),('new sizing, no sectors',ym,wk,no)]+[('new sizing, '+k,ym,wk,v) for k,v in S.items()]:
    a=run(tgt(no,sz,rv),on,pk)[0]; c=run(tgt(E21,sz,rv),on,pk)[0]; line(lab,a); line('   + 21-day exit',c); print('      gain range 99-26',ci(c,a,'1999-02-01'),' 20-26',ci(c,a,'2020-01-02'))
D0,D1=tgt(no,one,yes),tgt(E21,one,yes); x=((D0-D1).abs()>1e-6).loc['1999-02-01':]; g=(x!=x.shift()).cumsum(); a,c=[np.log1p(run(q,no,pk)[0])*100 for q in (D0,D1)]
print('--- on the LIVE model: periods where the exit changes the weight (gain in log pts)')
for _,s in x[x].groupby(g[x]):
    i=idx.get_loc(s.index[0]); j=min(idx.get_loc(s.index[-1])+3,len(idx)); w=idx[i:j]; print(s.index[0].date(),s.index[-1].date(),len(s),round((c-a).reindex(w).sum(),2))
