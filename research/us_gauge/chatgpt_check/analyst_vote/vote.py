"""Analyst vote (D10) on top of G21 + simple sector switch, own engine. Reads: package prices (KAIROS_PKG), my market_store, ChatGPT's private target pulls."""
import sys,glob,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'exit_package'))
from base import *
ST='/Users/larazanella/Library/CloudStorage/Dropbox/Tools_In_Construction/data/market_store/BBG_'
W='/Users/larazanella/Documents/Codex/2026-12-16/ar/work/decision/herculis/sector_vote_%s_2026_12_23/build/private/20*.csv'
M=dict(zip(SEC,'S5MATR S5ENRS S5FINL S5INDU S5INFT S5CONS S5UTIL S5HLTH S5COND'.split()))
raw=pd.concat([pd.read_csv(f,parse_dates=['date']) for k in ('early','dates') for f in glob.glob(W%k)]).drop_duplicates(['date','symbol']).pivot(index='date',columns='symbol',values='target')[list(M.values())]; raw.columns=SEC
sx=pd.concat({k:pd.read_csv(ST+v+'.csv',index_col=0,parse_dates=True).iloc[:,0].dropna() for k,v in M.items()},axis=1)
s=signals(tm,mk); T=target(s,rule(s,'G21')); on=screen(T); D6=(RK*6).round(6)
def vote(n=10,flip=False):
    o={}
    for d in RK.index:
        i=di.get_loc(d); e,q=di[i-1],di[i-1-n]
        if q in raw.index and e in sx.index:
            u=(raw.loc[q]/sx.loc[e]-1)
            if u.notna().all(): o[d]=u.rank(ascending=flip)
    return pd.DataFrame(o).T
def choose(V,w=1.):
    o={}
    for d,r in D6.iterrows():
        pl={x:i for i,x in enumerate(sorted(SEC,key=lambda s:(r[s],s)))}; t=r+(w*V.loc[d] if d in V.index else 0)
        o[d]=sorted(SEC,key=lambda s:(round(t[s],6),pl[s]))[:5]
    return o
BASE=choose(pd.DataFrame(index=[]),0)
def used(pk): # reviews where the basket really differs while the switch is on
    r=[]
    for i,d in enumerate(RK.index):
        e=RK.index[i+1] if i+1<len(RK) else di[-1]+pd.Timedelta(days=1); q=(on&(T>0)).loc[d:e-pd.Timedelta(days=1)]
        if q.any() and set(pk[d])!=set(BASE[d]): r.append(d)
    return r
P={'since99':('1999-02-01',END),'to2019':('1999-02-01','2019'),'since20':('2020',END),'since21':('2021-01-04',END),'since22':('2022',END)}
def sc(r): return [sh(r.loc[a:b]) for a,b in P.values()]+[sh(r.loc['1999-02-01':][lambda q:q.index.year!=2020])]
