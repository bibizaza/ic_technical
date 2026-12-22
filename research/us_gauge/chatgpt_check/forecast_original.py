"""Original forecast recipe, own code, ChatGPT's archived inputs. Question: does it need the 406 pre-1998 observations?"""
from engine import *; import zipfile, io
Q='/Users/larazanella/Documents/Codex/2026-12-16/ar/outputs/KAIROS-SPX-Consistency-2026-12-17-research.zip'
npz=lambda n: np.load(io.BytesIO(zipfile.ZipFile(Q).read('KAIROS-SPX-Consistency-2026-12-17/inputs/'+n)))
OUT=pathlib.Path(__file__).parent; ROWS=[]
pk=picks(5)
def panel(z):
    dt=pd.to_datetime(z['dates']); f=z['funds']; bl=z['bills']; n=len(dt); fst=np.flatnonzero(~pd.Index(dt.to_period('M')).duplicated()); m=len(z['rank'])
    fst=fst[-m:] if len(fst)>=m else fst; assert len(fst)==m,(len(fst),m)
    def port(share):                                   # decide at t, trade t+1, earn from t+2, drift in between
        h=np.zeros(f.shape[1]); h[0]=1.; w=dict(zip(fst+1,share)); o=np.zeros(n)
        for i in range(n):
            o[i]=h@f[i]; h=h*(1+f[i])/(1+o[i])
            if i in w: h=w[i].copy()
        return o
    pure=np.column_stack([np.zeros(m),z['rank']]); mixw=pure*(1-z['broad'][:,None]); mixw[:,0]=z['broad']
    M=f[:,0]-bl; D_=port(pure)-bl; B_=port(mixw)-bl; nav=np.cumprod(1+f,axis=0); X=np.full((m,27),np.nan); Y=np.full(m,np.nan); end=np.full(m,np.datetime64('2262-01-01'),dtype='datetime64[ns]')
    for j,t in enumerate(fst):
        if j+1<m and fst[j+1]+1<n: e=fst[j+1]+1; Y[j]=(B_[t+2:e+1]-M[t+2:e+1]).sum(); end[j]=dt[e]
        if t<252: continue
        r=[]
        for h in (63,126,252):
            x,y=M[t-h+1:t+1],D_[t-h+1:t+1]; g=nav[t]/nav[t-h]; be=np.cov(x,y)[0,1]/x.var(ddof=1)
            r+=[x.sum(),y.sum(),np.prod(1+y+bl[t-h+1:t+1])-g[0],252**.5*(y.mean()/y.std(ddof=1)-x.mean()/x.std(ddof=1)),252**.5*x.std(ddof=1),y.std(ddof=1)/x.std(ddof=1),(g[1:]>g[0]+1e-10).mean(),252*(y.mean()-be*x.mean())]
        X[j]=r+[M[t-20:t+1].std(ddof=1)/M[t-125:t+1].std(ddof=1),z['rate'][j],z['broad'][j]]
    return dt[fst],X,Y,end,fst
zu,zo=npz('US.npz'),npz('old.npz'); d,X,Y,E,_=panel(zu); d0,X0,Y0,E0,f0=panel(zo)
k0=(f0>=int(zo['start']))&(E0<np.datetime64('1998-01-01'))&np.isfinite(X0).all(1)&np.isfinite(Y0); print('older observations',k0.sum())
def fc(old=None,win=None,lam=.25,minobs=36,log=None):
    o=np.flatnonzero(k0); o=o if old is None else o[len(o)-old:]; k=np.isfinite(X).all(1)&np.isfinite(Y)
    A=np.vstack([X0[o],X[k]]); yy=np.r_[Y0[o],Y[k]]; kn=np.r_[E0[o],E[k]]; st_=np.r_[d0[o],d[k]]; p=np.full(len(d),np.nan)
    for i in range(len(d)):
        ok=np.flatnonzero(kn<=np.datetime64(d[i])); ok=ok if win is None else ok[-win:]
        if len(ok)<minobs or not np.isfinite(X[i]).all(): continue
        a,y=A[ok],yy[ok]; m,s=a.mean(0),a.std(0); s=np.where(s<1e-10,1,s); Z=np.clip((a-m)/s,-4,4); c0=Z.mean(0); Z=Z-c0
        p[i]=y.mean()+(np.clip((X[i]-m)/s,-4,4)-c0)@np.linalg.solve(Z.T@Z+np.eye(27)*len(Z)*lam,Z.T@(y-y.mean()))
        if log is not None: log.append((d[i].date(),len(ok),pd.Timestamp(st_[ok[0]]).date(),pd.Timestamp(kn[ok[-1]]).date(),p[i]))
    return p
def sw(p,buf=.002):
    a,o=False,[]
    for v in p: a=True if v>buf else False if v<-buf else a; o.append(a)
    return pd.Series(o,index=d).reindex(idx).ffill().fillna(False).astype(bool)&mkt
def show(n,p,**k):
    r=run(T,sw(p,**k),pk)[0]; ROWS.append((n,st(r)[0],st(r,b='2019-12-31')[0],st(r,'2020-01-02')[0],st(r,'2020-01-02','2025-12-31')[0])); g=np.isfinite(p)&np.isfinite(Y); q=g&(d>='2020'); q9=g&(d<'2020')
    print(f'{n:40s} 99-26 %.3f 99-19 %.3f 20-26 %.3f 20-25 %.3f'%(st(r)[0],st(r,b='2019-12-31')[0],st(r,'2020-01-02')[0],st(r,'2020-01-02','2025-12-31')[0]),'| right sign <2020 %.0f%% >=2020 %.0f%%, corr %.2f / %.2f'%(100*(np.sign(p)==np.sign(Y))[q9].mean(),100*(np.sign(p)==np.sign(Y))[q].mean(),np.corrcoef(p[q9],Y[q9])[0,1],np.corrcoef(p[q],Y[q])[0,1]),flush=True)
if __name__=='__main__':
    p=fc(); g=np.isfinite(zu['test'])&np.isfinite(p); print('v ChatGPT stored forecast: max diff',np.abs(p-zu['test'])[g].max(),'corr',np.corrcoef(p[g],zu['test'][g])[0,1])
    print('switch days different',(sw(p)!=(sig.booster.reindex(idx).ffill().fillna(False).astype(bool))).loc['1999-02-01':].sum())
    show('ORIGINAL recipe (406 older obs)',p)
    for o in (300,200,100,50,0): show(f'older obs kept: last {o}',fc(o))
    for w in (120,180,240,360,480): show(f'rolling window {w} months',fc(None,w))
    for l in (.05,.1,.5,1.): show(f'penalty {l}',fc(lam=l))
    for bf in (0.,.001,.003,.004): show(f'on/off limit {bf*100:.1f} pt',p,buf=bf)
    pd.DataFrame(ROWS,columns=['test','sharpe_1999_2026','sharpe_1999_2019','sharpe_2020_2026','sharpe_2020_2025']).round(4).to_csv(OUT/'results_original_recipe.csv',index=False)
    W=[]
    for name,kw in [('original',{})]+[(f'older_{o}',dict(old=o)) for o in (300,200,100,50,0)]+[(f'rolling_{w}',dict(win=w)) for w in (120,180,240,360,480)]:
        L=[]; fc(log=L,**kw); W+=[(name,)+x for x in L]
    pd.DataFrame(W,columns=['test','decision_date','observations','first_observation','last_completed_outcome','forecast_per_month']).to_csv(OUT/'training_windows.csv',index=False)
