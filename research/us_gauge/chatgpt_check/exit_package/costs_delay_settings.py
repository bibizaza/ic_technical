from base import *
T,A,rz,O=pd.read_pickle(__import__('os').environ.get('TMPDIR','/tmp')+'/one.pkl'); s=signals(tm,mk); pk=picks(); no=pd.Series(False,index=di)
def show(lab,r,extra=''):
    r=r.net if hasattr(r,'net') else r; q=r.loc['1999-02-01':]
    print(f'{lab:36s} 99-26 %.3f | to2019 %.3f | no2020 %.3f | 21-26 %.3f | fall99 %.1f%% fall21 %.1f%% {extra}'%(sh(q),sh(q.loc[:'2019']),sh(q[q.index.year!=2020]),sh(r.loc['2021-01-04':]),st(q)[2]*100,st(r.loc['2021-01-04':])[2]*100),flush=True)
print('## costs and delay')
for lab,kw in (('20bp',dict(cost=.002)),('1 day later',dict(delay=2)),('both',dict(cost=.002,delay=2)),('fresh account 2021',dict(start='2021-01-04'))):
    for k in ('C','D','G21'):
        r=run(T[k],screen(T[k]),pk,**kw)
        if 'start' in kw: print(lab,k,'21-26 %.3f'%sh(r.net))
        else: show(lab+' '+k,r)
print('## earnings feeds arrive late')
for lag in (1,2,5,10,21):
    q=signals(tm,mk,lagE=lag)
    for k in ('C','G21'): t=target(q,rule(q,k)); show(f'late {lag} {k}',run(t,screen(t),pk)); 
print('## exit settings, with sectors')
J=[(f'mean {n}d',dict(n=n)) for n in (5,10,15,30,42,63)]+[(f'fall {h}d',dict(h=h)) for h in (21,42,84,126)]+[('mean<-0.1',dict(t=-.1)),('mean<+0.1',dict(t=.1))]
for l,k in J: t=target(s,E(s,**k)); show(l,run(t,screen(t),pk))
print('## look-ahead: cut the data and recompute')
for cut in ('2003-06-30','2012-03-15','2020-03-20','2025-04-10'):
    q=signals(tm.loc[:cut],mk.loc[:cut]); bad=0
    for k in ('C','D','G21'):
        a=(q['intended'](rule(q,k))*q['ym']).loc['1998-12-22':]; b=(s['intended'](rule(s,k))*s['ym']).loc[a.index]; bad+=int(((a-b).abs()>1e-9).sum())
    print(cut,'days changed',bad)
