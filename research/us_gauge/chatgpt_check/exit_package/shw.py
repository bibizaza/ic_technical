from base import *
def show(lab,r,extra=''):
    r=r.net if hasattr(r,'net') else r; q=r.loc['1999-02-01':]
    print(f''+lab.replace('%','%%').ljust(36)+f' 99-26 %.3f | to2019 %.3f | no2020 %.3f | 21-26 %.3f | fall99 %.1f%% fall21 %.1f%% {extra}'%(sh(q),sh(q.loc[:'2019']),sh(q[q.index.year!=2020]),sh(r.loc['2021-01-04':]),st(q)[2]*100,st(r.loc['2021-01-04':])[2]*100),flush=True)
