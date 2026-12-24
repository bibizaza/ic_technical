"""Random votes: same rule, but the analyst rank is replaced by (r) a new random order each review or (f) one random fixed order for all reviews."""
from vote import *
from multiprocessing import Pool
V=vote(); idx=V.index
def one(a):
    kind,seed=a; g=np.random.default_rng(seed); p=np.array([g.permutation(9)+1. for _ in idx]) if kind=='r' else np.tile(g.permutation(9)+1.,(len(idx),1))
    q=choose(pd.DataFrame(p,index=idx,columns=SEC)); return [kind,len(used(q))]+sc(run(T,on,q).net)
if __name__=='__main__':
    cols=list(P)+['no2020']; b=np.array(sc(run(T,on,BASE).net)); v=np.array(sc(run(T,on,choose(V)).net))
    with Pool(6) as p: r=pd.DataFrame(p.map(one,[(k,i) for k in 'rf' for i in range(500)],chunksize=10),columns=['kind','n']+cols)
    for k,n in (('r','new random order each month'),('f','one fixed random order')):
        x=r[r.kind==k][cols]; print(n,'changes median',r[r.kind==k].n.median()); print(pd.DataFrame({'no vote':b,'median random':x.median(),'real vote':v,'share random beats no vote':(x>b).mean(),'share random >= real vote':(x>=v).mean()}).round(3).to_string())
