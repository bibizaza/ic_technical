"""21-day exit without the sector switch: change one setting at a time."""
from forecast_original import *
neg=rz<0; no=pd.Series(False,index=idx); yes=~no; one=pd.Series(1.,index=idx); pk=picks(5)
def tgt(e,size,rv): return band(intended(neg&((dm<45)|e),neg&((dm<30)|e))*size,rv)
E=lambda n=21,h=63,t=0.: neg&(rz.diff(h)<0)&(rz.rolling(n).mean()<t)
J=[('no extra exit',no),('21 days, 63 days (ChatGPT)',E())]+[(f'mean of {n} days',E(n)) for n in (5,10,15,30,42,63)]+[(f'fall over {h} days',E(h=h)) for h in (21,42,84,126)]+[('mean < -0.1',E(t=-.1)),('mean < +0.1',E(t=.1)),('no mean test',neg&(rz.diff(63)<0)),('no trend, earnings alone',neg)]
for lab,sz,rv in (('LIVE daily KAIROS',one,yes),('new sizing, no sectors',ym,wk)):
    print(lab)
    for n,e in J:
        r=run(tgt(e,sz,rv),no,pk)[0]; a,b_=st(r),st(r,'2020-01-02'); print(f'  {n:30s} 99-26 %.3f %.1f%%/yr fall %.1f%% | 99-19 %.3f | 20-26 %.3f %.1f%%/yr fall %.1f%%'%(a[0],a[1]*100,a[2]*100,st(r,b='2019-12-31')[0],b_[0],b_[1]*100,b_[2]*100),flush=True)
