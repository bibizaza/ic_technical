import sys,glob; D=__import__('os').environ['KAIROS_PKG'].rstrip('/'); sys.path.insert(0,D+'/reference'); sys.dont_write_bytecode=True
import pathlib,pandas as pd, kairos_us as ku, check
raw,tape=ku.read_history(pathlib.Path(D)); out={}
for k in ('C','D','G21'):
    t=ku.trend_and_size(raw,tape,k); d=ku.sector_decision(t,tape,'ranked',start=ku.START); out[k]=(d,check.ledger(d,tape))
pd.to_pickle(out,__import__('os').environ.get('TMPDIR','/tmp')+'/ref.pkl'); check.core(pathlib.Path(D))
