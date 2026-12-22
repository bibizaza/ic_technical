from base import *
import warnings; warnings.filterwarnings('ignore')
T,A,rz,O=pd.read_pickle(__import__('os').environ.get('TMPDIR','/tmp')+'/one.pkl'); ref=pd.read_pickle(__import__('os').environ.get('TMPDIR','/tmp')+'/ref.pkl'); s=signals(tm,mk); pk=picks(); no=pd.Series(False,index=di)
print('## match with reference')
for k in T:
    d=ref[k][0]; W=pd.DataFrame(0.,index=di,columns=F); 
    print(k,'equity days different',int(((T[k]-d.equity).abs()>1e-9).sum()),'switch days different',int(((O[k]&(T[k]>0))!=d.sector_active).sum()),'daily net max diff bp',round(float((A[k+' sectors'].net-ref[k][1].net).loc['1999-02-01':].abs().max()*1e4),2))
c=A['C sectors'].net; g=A['G21 sectors'].net; dd=A['D sectors'].net
print('## windows'); cal=pd.read_csv(D+'calendar.csv',parse_dates=['start','end']); cal['w']=cal.window.astype(str)
def cmp(a,b,rows,ex20=False):
    S=[0,0,0,0];M=[0,0,0]
    for _,r in rows.iterrows():
        x,y=a.loc[r.start:r.end],b.loc[r.start:r.end]
        p,q=st(x),st(y); u=p[0]-q[0]; v=p[2]-q[2]
        S[3 if not np.isfinite(u) else 0 if u>1e-9 else 1 if u<-1e-9 else 2]+=1; M[0 if v>1e-9 else 1 if v<-1e-9 else 2]+=1
    return 'Sharpe W/L/T/undef',S,'fall W/L/T',M
print(cal.w.value_counts().to_dict())
main=cal[cal.w.isin(['1','3','5'])]; h20=(main.start<='2020-12-31')&(main.end>='2020-01-01')
for lab,a,b in (('G21 vs C',g,c),('G21 vs D',g,dd),('G21 vs C, SPY only',A['G21 SPY only'].net,A['C SPY only'].net)):
    print(lab); 
    for n,r in [('all',main),('no 2020',main[~h20]),('start>=2021',main[main.start>='2021'])]+[(w+'y',main[main.w==w]) for w in '135']+[('years',cal[cal.w=='year'])]: print('  ',n,len(r),*cmp(a,b,r))
print('## paired block test G21-C, Sharpe gain')
def boot(a,b,lo,hi=END,B=63,n=20000,seed=1,drop=False):
    a,b=a.loc[lo:hi],b.loc[lo:hi]
    if drop: a,b=[q[q.index.year!=2020] for q in (a,b)]
    k=cash.reindex(a.index).to_numpy(); X=np.c_[a.to_numpy()-k,b.to_numpy()-k]; m=len(X); r=np.random.default_rng(seed); nb=-(-m//B)
    Y=np.vstack([X,X[:B]]); cs=np.vstack([np.zeros(4),np.cumsum(np.c_[Y,Y**2],axis=0)]); blk=cs[B:B+m]-cs[:m]
    q=blk[r.integers(0,m,(n,nb))].sum(axis=1)/(nb*B); z=q[:,:2]/np.sqrt(q[:,2:]-q[:,:2]**2)*252**.5; u=z[:,0]-z[:,1]
    return round(sh(a)-sh(b),3),np.quantile(u,[.025,.975]).round(2),'P(gain<=0) %.3f'%(u<=0).mean()
for lab,a,b in (('G21-C sectors',g,c),('G21-C SPY only',A['G21 SPY only'].net,A['C SPY only'].net),('G21-D sectors',g,dd),('sectors vs SPY only (C)',c,A['C SPY only'].net),('sectors vs SPY only (G21)',g,A['G21 SPY only'].net)):
    print(lab,'since99',*boot(a,b,'1999-02-01'),'| no2020',*boot(a,b,'1999-02-01',drop=True),'| to2019',*boot(a,b,'1999-02-01','2019'),'| since2021',*boot(a,b,'2021-01-04'))
print('other blocks G21-C no2020',{B:boot(g,c,'1999-02-01',B=B,drop=True)[1:] for B in (21,126,252)})
print('## episodes G21 vs C (sectors): log-pt gain'); x=((T['C']-T['G21']).abs()>1e-9).loc['1999-02-01':]; gg=(x!=x.shift()).cumsum(); L=(np.log1p(g)-np.log1p(c))*100; ev=[]
for _,q in x[x].groupby(gg[x]):
    i=di.get_loc(q.index[0]); j=min(di.get_loc(q.index[-1])+3,len(di)); w=di[i:j]; ev.append((q.index[0],q.index[-1],len(q),L.reindex(w).sum(),((np.log1p(A['G21 SPY only'].net)-np.log1p(A['C SPY only'].net))*100).reindex(w).sum()))
ev=pd.DataFrame(ev,columns=['from','to','days','gain','gainSPYonly']).round(2); print(ev.to_string()); print('sum',ev.gain.sum(),'wins',int((ev.gain>0).sum()),'of',len(ev),'total log gain',round(L.loc['1999-02-01':].sum(),2))
print('## undo the best decisions'); cur=T['G21'].copy()
for n,(_,e) in enumerate(ev.sort_values('gain',ascending=False).head(4).iterrows(),1):
    cur.loc[e['from']:e['to']]=T['C'].loc[e['from']:e['to']]; r=run(cur,screen(cur),pk).net; print('without best',n,'99-26 %.3f'%sh(r.loc['1999-02-01':]),'no2020 %.3f'%sh(r.loc['1999-02-01':][lambda q:q.index.year!=2020]),'21-26 %.3f'%sh(r.loc['2021-01-04':]))
