from shw import show
from base import *
T,A,rz,O=pd.read_pickle(__import__('os').environ.get('TMPDIR','/tmp')+'/one.pkl'); pk=picks(); no=pd.Series(False,index=di); on1=pd.Series(True,index=di); t=T['G21']; tc=T['C']
print('\n##### SECTOR PART (G21 sizing)'); show('SPY only',run(t,no,pk)); show('package rule',run(t,screen(t),pk)); show('sectors always on',run(t,on1&(RK.iloc[:,0].reindex(di).ffill().notna()),pk))
show('no recovery part',run(t,screen(t,recov=False),pk)); show('no market test',run(t,screen(t,market=False),pk)); show('no 2% check',run(t,screen(t,mn=0),pk))
for m in (42,63,84,105,147,168,189,252): show(f'market test {m}d',run(t,screen(t,mh=m),pk))
for a,b in ((.05,.2),(.15,.2),(.2,.2),(.1,.1),(.1,.15),(.1,.25),(.1,.3)): show(f'recovery {a:.0%}/{b:.0%}',run(t,screen(t,reb=a,fall=b),pk))
for l in (63,252): show(f'recovery lookback {l}',run(t,screen(t,lk=l),pk))
for m in (.01,.015,.025,.03,.04): show(f'min {m:.1%}',run(t,screen(t,mn=m),pk))
for k in (3,4,6,7,9): show(f'{k} sectors',run(t,screen(t),picks(k)))
hi={d:sorted(SEC,key=lambda s:(-round(r[s],11),s))[:5] for d,r in RK.iterrows()}; show('5 HIGHEST beta instead',run(t,screen(t),hi))
print('sector minus SPY, log pts by year'); L=(np.log1p(A['G21 sectors'].net)-np.log1p(A['G21 SPY only'].net))*100; print(L.loc['1999-02-01':].groupby(L.loc['1999-02-01':].index.year).sum().round(1).to_dict())
print('## last month 16 Nov - 15 Dec 2026'); 
for k,a in A.items(): print(k,round(((1+a.net.loc['2026-11-16':]).prod()-1)*100,2))
print('SPY',round(((1+Rm.SPY.loc['2026-11-16':]).prod()-1)*100,2)); print(pd.DataFrame({k:T[k] for k in T}).assign(z=rz,zm=rz.rolling(21).mean(),d63=rz.diff(63),sect=O['G21']).loc['2026-11-02':].iloc[::3].round(2).to_string())
