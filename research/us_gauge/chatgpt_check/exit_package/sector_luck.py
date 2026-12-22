from shw import show
from base import *
import itertools
T,A,rz,O=pd.read_pickle(__import__('os').environ.get('TMPDIR','/tmp')+'/one.pkl'); pk=picks(); t=T['G21']; no=pd.Series(False,index=di); on=screen(t); a=A['G21 sectors'].net; b=A['G21 SPY only'].net
n26=lambda r:r.loc['1999-02-01':'2025']; print('to end 2025: sectors %.3f SPY only %.3f C sectors %.3f C SPY %.3f'%tuple(sh(n26(x)) for x in (a,b,A['C sectors'].net,A['C SPY only'].net)))
R=[]
for c in itertools.combinations(SEC,5):
    r=run(t,on,{d:list(c) for d in pk}).net; R.append((c,sh(r.loc['1999-02-01':]),sh(r.loc['2021-01-04':])))
R=pd.DataFrame(R,columns=['c','s99','s21']); print('126 fixed baskets, same switch: s99 median %.3f, share beating ranked %.2f | s21 median %.3f, share %.2f'%(R.s99.median(),(R.s99>=sh(a.loc['1999-02-01':])).mean(),R.s21.median(),(R.s21>=sh(a.loc['2021-01-04':])).mean())); print(R.sort_values('s99').iloc[[-1,-2,0]].to_string())
rec=screen(t,recov=False); m=pd.Series(~pd.Index(di.to_period('M')).duplicated(),index=di)&(t>0); x=(rec&~on)
print('days with market pass but recovery block',int(x.sum()),'months',x[x].index.to_period('M').unique().astype(str).tolist())
g=np.random.default_rng(0); q=[]
v=on.to_numpy(); lo=di.get_loc(pd.Timestamp('1999-07-01'))
for s in g.integers(126,len(v)-lo-126,200):
    o=v.copy(); o[lo:]=np.roll(v[lo:],s); r=run(t,pd.Series(o,index=di),pk).net; q.append((sh(r.loc['1999-02-01':]),sh(r.loc['2021-01-04':])))
q=np.array(q); print('200 shifted switches: median',np.median(q,0).round(3),'share >= real',(q>=[sh(a.loc['1999-02-01':]),sh(a.loc['2021-01-04':])]).mean(0))
