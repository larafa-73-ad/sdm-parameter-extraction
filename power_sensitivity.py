"""Effect of the fitted SDM parameters on predicted module maximum power (runs.csv, runs_mslm.csv)."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
r=pd.concat([pd.read_csv('runs.csv'),pd.read_csv('runs_mslm.csv')],ignore_index=True)
T={3903:25.2,4482:25.3,3602:24.1,4173:25.1}
k,q=1.380649e-23,1.602176634e-19
ALPHA=0.0005  # assumed relative temperature coefficient of Iph (1/K)
def pmax(p,G,Tc,T0):
    T1,T2=T0+273.15,Tc+273.15
    Eg=lambda t:1.121*(1-0.0002677*(t-298.15))
    a=p.n*60*k*T2/q
    I0=p.I0*(T2/T1)**3*np.exp((q/k)*(Eg(T1)/T1-Eg(T2)/T2))
    Iph=G/1000*p.Iph*(1+ALPHA*(Tc-T0))
    Rsh=p.Rsh*1000/G
    Vd=np.linspace(0,a*np.log(Iph/I0+1),20001)
    I=Iph-I0*np.expm1(Vd/a)-Vd/Rsh
    return np.max((Vd-I*p.Rs)*I)
cond={'meas':(1000,None),'G200':(200,25.0),'G800':(800,50.0)}
for c,(G,Tc) in cond.items():
    r[c]=[pmax(p,G,T[p['mod']] if Tc is None else Tc,T[p['mod']]) for _,p in r.iterrows()]
for m,g in r.groupby('mod'):
    ref=g[g.algo=='MSLM'].sort_values('rmse').iloc[0]
    for c in cond: r.loc[g.index,'d_'+c]=100*(g[c]/ref[c]-1).abs()
order=['PSO','GA','GWO','LSHADE','CMAES','MSLM']
for c in cond:
    print(c); print(r.groupby('algo')['d_'+c].quantile([.5,.95]).unstack().loc[order].round(3))
ok=r[r.rmse<=1.01*r.groupby('mod').rmse.transform('min')]
print('max within 1% of best:',ok[['d_'+c for c in cond]].max().round(3).to_dict(),len(ok))
plt.figure(figsize=(6.3,3.2))
plt.boxplot([np.maximum(r[r.algo==a].d_G800,1e-5) for a in order])
plt.xticks(range(1,7),['PSO','GA','GWO','L-SHADE','CMA-ES','MS-LM'])
plt.yscale('log'); plt.ylabel('|ΔPmax| at 800 W/m², 50 °C (%)'); plt.tight_layout(); plt.savefig('fig9.png',dpi=300)
