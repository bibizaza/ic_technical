from vote import *
cols=list(P)+['no2020']; out={}; V=vote(); pv=choose(V); b=run(T,on,BASE).net; v=run(T,on,pv).net
def add(k,r): out[k]=[round(x,3) for x in sc(r)]
add('no vote',b); add('vote D10',v); u=used(pv); print('reviews changed',len(u),'since 2020',[x.date().isoformat() for x in u if x.year>=2020])
print('growth/yr since99 %.2f%% -> %.2f%%, since20 %.2f%% -> %.2f%%, fall %.2f%% -> %.2f%%'%tuple(100*x for x in (st(b.loc['1999-02-01':])[1],st(v.loc['1999-02-01':])[1],st(b.loc['2020':])[1],st(v.loc['2020':])[1],st(b.loc['1999-02-01':])[2],st(v.loc['1999-02-01':])[2])))
oc=dict(pv); oc[pd.Timestamp('2023-10-02')]=BASE[pd.Timestamp('2023-10-02')]; add('vote, no Oct 2023 vote',run(T,on,oc).net)
for n in (1,2,3,4,5): add(f'vote D{n}',run(T,on,choose(vote(n))).net)
for w in (.5,1.5,2,3,6): add(f'vote weight {w}',run(T,on,choose(V,w)).net)
add('REVERSED vote (least upside)',run(T,on,choose(vote(flip=True))).net)
add('average analyst rank, fixed',run(T,on,choose(pd.DataFrame([V.mean()]*len(V),index=V.index))).net)
for l,kw in (('20bp',dict(cost=.002)),('1 day late',dict(delay=2)),('both',dict(cost=.002,delay=2))): add(l+' no vote',run(T,on,BASE,**kw).net); add(l+' vote',run(T,on,pv,**kw).net)
g={}
for d in u:
    q=dict(pv); q[d]=BASE[d]; r=run(T,on,q).net; g[d]=(sh(v.loc['1999-02-01':])-sh(r.loc['1999-02-01':]),sh(v.loc['2020':])-sh(r.loc['2020':]),(np.log1p(v)-np.log1p(r)).sum()*100,' '.join(sorted(set(BASE[d])-set(pv[d])))+'>'+' '.join(sorted(set(pv[d])-set(BASE[d]))))
g=pd.DataFrame(g,index=['s99','s20','logpt','swap']).T; print(g.assign(logpt=g.logpt.astype(float).round(2)).sort_values('logpt').pipe(lambda x:pd.concat([x.head(4),x.tail(6)]))[['logpt','swap']].to_string()); print('helped',int((g.logpt>0).sum()),'of',len(g),'sum log pts',round(g.logpt.sum(),2))
rk=g.logpt.astype(float).sort_values(ascending=False).index; r20=[d for d in rk if d.year>=2020]
for n in (1,2,3): q=dict(pv); q.update({d:BASE[d] for d in rk[:n]}); add(f'without best {n}',run(T,on,q).net); q=dict(pv); q.update({d:BASE[d] for d in r20[:n]}); add(f'without best {n} since 2020',run(T,on,q).net)
print(pd.DataFrame(out,index=cols).T.to_string())
def boot(a,b,lo,hi=END,B=63,n=20000,no20=False):
    a,b=a.loc[lo:hi],b.loc[lo:hi]
    if no20: a,b=[q[q.index.year!=2020] for q in (a,b)]
    k=cash.reindex(a.index).to_numpy(); X=np.c_[a.to_numpy()-k,b.to_numpy()-k]; m=len(X); r=np.random.default_rng(1); nb=-(-m//B); Y=np.vstack([X,X[:B]]); cs=np.vstack([np.zeros(4),np.cumsum(np.c_[Y,Y**2],axis=0)]); K=cs[B:B+m]-cs[:m]
    q=K[r.integers(0,m,(n,nb))].sum(axis=1)/(nb*B); z=q[:,:2]/np.sqrt(q[:,2:]-q[:,:2]**2)*252**.5; x=z[:,0]-z[:,1]; return round(sh(a)-sh(b),3),np.quantile(x,[.025,.975]).round(3),round((x<=0).mean(),3)
for k,(a,e) in P.items(): print('gain',k,*boot(v,b,a,e))
print('gain no2020',*boot(v,b,'1999-02-01',no20=True))
