from engine import *; OUT=pathlib.Path(__file__).parent; W=[]
pk=picks(5); S0=run(T,pd.Series(False,index=idx),pk)[0]; so=(his.IC_Core_sectors>1e-6).reindex(idx).shift(-1); on=so.where(T>0).ffill().fillna(False).astype(bool)
ms=[d for d in idx[first] if d>=pd.Timestamp('2000-01-03')]; loc={d:idx.get_loc(d) for d in ms}
# trial basket: 5 picks, monthly, daily returns (no costs)
bk=pd.Series(np.nan,index=idx); ks=list(pk)
for i,d in enumerate(ks):
    a=idx.get_loc(d)+2; z=idx.get_loc(ks[i+1])+2 if i+1<len(ks) else len(idx); bk.iloc[a:z]=R[pk[d]].mean(axis=1).iloc[a:z]
S=spx.to_numpy(); K=cash.to_numpy(); Bk=bk.to_numpy(); PX=(1+R[SEC]).cumprod().to_numpy(); X=(1+spx).cumprod().to_numpy()
F=[]
for d in ms:
    i=loc[d]; f=[]
    for h in (63,126,252):
        s=S[i-h+1:i+1]-K[i-h+1:i+1]; q=Bk[i-h+1:i+1]-K[i-h+1:i+1]
        be=np.cov(q,s)[0,1]/s.var(ddof=1); f+=[s.sum(),q.sum(),np.prod(1+Bk[i-h+1:i+1])-np.prod(1+S[i-h+1:i+1]),(q.mean()/q.std()-s.mean()/s.std())*252**.5,s.std()*252**.5,q.std()/s.std(),(PX[i]/PX[i-h]-1>X[i]/X[i-h]-1).mean(),(q-be*s).mean()*252]
    s=S[i-125:i+1]; f+=[s[-21:].std()/s.std(),ym.iloc[i],T.iloc[i]]; F.append(f)
F=np.array(F)
def fc(hm,lam=.25,minobs=36):
    y=np.full(len(ms),np.nan); done=np.full(len(ms),10**9)
    for k in range(len(ms)-hm):
        i,j=loc[ms[k]],loc[ms[k+hm]]+1
        if j<len(idx): y[k]=(Bk[i+2:j+1]-S[i+2:j+1]).sum()/hm; done[k]=j
    p=np.full(len(ms),np.nan)
    for k,d in enumerate(ms):
        ok=(done<=loc[d])&np.isfinite(F).all(1)
        if ok.sum()<minobs or not np.isfinite(F[k]).all(): continue
        W.append((hm,lam,d.date(),int(ok.sum()),ms[int(np.flatnonzero(ok)[0])].date(),idx[done[ok].max()].date())); m,s=F[ok].mean(0),F[ok].std(0)+1e-12; Z=np.clip((F[ok]-m)/s,-4,4); x=np.clip((F[k]-m)/s,-4,4); c0=Z.mean(0); Z=Z-c0
        p[k]=y[ok].mean()+(x-c0)@np.linalg.solve(Z.T@Z+np.eye(Z.shape[1])*len(Z)*lam,Z.T@(y[ok]-y[ok].mean()))
    return p
def sw(p,buf=.002):
    st_,o=False,[]
    for v in p:
        if v>buf: st_=True
        elif v<-buf: st_=False
        o.append(st_)
    return pd.Series(o,index=ms).reindex(idx).ffill().fillna(False).astype(bool)
his_f=sig.booster.reindex(ms).fillna(False).astype(bool); mk=mkt.reindex(ms)
print(f'{"same size, S&P only":34s} 99-26 %.3f 99-19 %.3f 20-26 %.3f 20-25 %.3f'%(st(S0)[0],st(S0,b="2019-12-31")[0],st(S0,"2020-01-02")[0],st(S0,"2020-01-02","2025-12-31")[0]))
for hm in (1,3):
    for lam in (.1,.25,1.):
        f=sw(fc(hm,lam))&mkt; r=run(T,f,pk)[0]; o=f.reindex(ms); q=o.index>='2020'
        print(f'my forecast h={hm}m penalty {lam:4}      ','99-26 %.3f 99-19 %.3f 20-26 %.3f 20-25 %.3f'%(st(r)[0],st(r,b="2019-12-31")[0],st(r,"2020-01-02")[0],st(r,"2020-01-02","2025-12-31")[0]),'agree with ChatGPT since 2020: %.0f%%'%(100*(o==his_f)[q&mk.to_numpy()].mean()),flush=True)
m23=on.copy(); m23.loc['2023-05':'2023-12']=mkt.loc['2023-05':'2023-12']; r=run(T,m23,pk)[0]; print('ChatGPT dates, sectors allowed May-Dec 2023: 20-26 %.3f'%st(r,"2020-01-02")[0])
m24=on.copy(); m24.loc['2023-05':'2024-12']=mkt.loc['2023-05':'2024-12']; r=run(T,m24,pk)[0]; print('ChatGPT dates, sectors allowed May 2023-Dec 2024: 20-26 %.3f 20-25 %.3f'%(st(r,"2020-01-02")[0],st(r,"2020-01-02","2025-12-31")[0]))
pd.DataFrame(W,columns=['horizon_months','penalty','decision_date','observations','first_observation','last_completed_outcome']).to_csv(OUT/'training_windows_first_six.csv',index=False)
