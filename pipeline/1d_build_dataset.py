"""[1단계-d] 2도 격자 학습 데이터셋 gpgp_ocean_data.csv 생성, 문헌값 보정, 관측 비교"""
import numpy as np,pandas as pd,json
F=np.load('field.npz');s=np.load('sim.npz');H,A,W=s['H'],s['A'],s['W']
nx,ny=144,60;R=lambda a:a[...,:ny,:nx].reshape(*a.shape[:-2],ny//2,2,nx//2,2)
sea=F['sea'];lat1,lon1=F['lat'],F['lon'];sa=R(sea.astype(float)).sum((1,3))
m=lambda a:R(a*sea).sum((-3,-1))/np.maximum(sa,1)
lat=lat1[:60:2]+.5;lon=lon1[:144:2]+.5
a1=(111.32*110.54*np.cos(np.radians(lat1)))[:,None]*sea;area=R(a1).sum((1,3))
h=R(H).sum((-3,-1));ag=R(A).sum((-3,-1));sm=np.zeros_like(h)
D=np.divide(h,area,where=area>0,out=np.zeros_like(h))          # 입자밀도
ok=sa>=2
# 1.6e6 km2 GPGP 해역: w=1에서 날짜변경선 동쪽 밀도 상위 격자
w1=list(W).index(1.);d=D[w1]*ok*(lon>=190)*(lat[:,None]>20)
o=np.argsort(-d.ravel());c=np.cumsum(area.ravel()[o]);Z=np.zeros(d.size,bool);Z[o[:np.searchsorted(c,1.6e6)+1]]=True;Z=Z.reshape(d.shape)
cal=79000e3/(h[w1][Z].sum())      # kg / (입자·년)
print('zone',area[Z].sum(),'lat',lat[Z.any(1)][[0,-1]],'lon',lon[Z.any(0)][[0,-1]]-360)
print('surviving fraction',79e3/(h[w1][Z].sum()/15)/ (300e4*15))
U,V,UE,VE=[F[q]for q in('U','V','UE','VE')]
def conv(a,b):
    dx=2*111320*np.cos(np.radians(lat1))[:,None];return -(np.gradient(a,axis=1)*2/dx+np.gradient(b,axis=0)/110540)
S=lambda a:sum(np.roll(np.roll(a,i,0),j,1) for i in(-1,0,1) for j in(-1,0,1))/9
ce=S(m(np.clip(conv(UE,VE),-2e-7,2e-7)))*86400*365.25 # /yr
rows=[]
for q,w in enumerate(W):
    for j,i in zip(*np.where(ok)):
        rows.append((lat[j],lon[i]-360 if lon[i]>180 else lon[i],j,i,w,D[q][j,i]*cal))
sp=np.hypot(m(U),m(V));dr=(np.degrees(np.arctan2(m(U),m(V)))%360);ws=m(F['ws']);ek=np.hypot(m(UE),m(VE))
d=pd.DataFrame(rows,columns=['latitude','longitude','j','i','wind_weight','density_kg_km2']);j,i=d.j,d.i
d['current_speed_ms']=sp[j,i].round(4);d['current_dir_deg']=dr[j,i].round(1);d['wind_speed_ms']=ws[j,i].round(2)
d['ekman_speed_ms']=(ek[j,i]*d.wind_weight).round(4);d['convergence_index']=(ce[j,i]*d.wind_weight).round(3)
d['log_density']=np.log10(d.density_kg_km2+.1).round(4);d['density_kg_km2']=d.density_kg_km2.round(3)
d['longitude_360']=d.longitude%360;d['area_km2']=area[j,i].round();d['gpgp_zone']=Z[j,i].astype(int)
cols=['latitude','longitude','longitude_360','current_speed_ms','current_dir_deg','wind_speed_ms','wind_weight','ekman_speed_ms','convergence_index','area_km2','gpgp_zone','density_kg_km2','log_density']
assert d[cols].notna().all().all();d[cols].to_csv('gpgp_ocean_data.csv',index=False);print(d.shape);print(d[cols].describe().T.to_string())
age=(ag[:,Z].sum(1)/h[:,Z].sum(1));kf=-np.log(1-.08)/age[w1]
sc=pd.DataFrame(dict(wind_weight=W,mean_age_yr=age,micro_pct=100*(1-np.exp(-kf*age)),sim_mass_t=h[:,Z].sum(1)*cal/1e3,prob_pct=100*h[:,Z].sum(1)/15));print(sc.round(3))
sc.round(4).to_csv('scenario_summary.csv',index=False)
P=np.load('paths.npz');p,si=P['p'],P['si'];jj=(p[:,1]//2).astype(int).clip(0,29);ii=((p[:,0]-117)//2).astype(int).clip(0,71)
z=Z[jj,ii];hit=z.any(0);fa=z.argmax(0);from sim import SRC;path=[]
for k,S0 in enumerate(SRC):
    q=np.where(hit&(si==k))[0];n=(si==k).sum()
    if len(q)<3: print(S0[0],n,len(q));continue
    T=fa[q]*10/365.25;L=np.array([np.abs(np.diff(p[:fa[x]+1,:,x],axis=0)).sum() for x in q]);b=q[L.argmin()];t=p[:fa[b]+1,:,b]
    path.append(dict(name=S0[0],lon=S0[1],lat=S0[2],w=S0[3],reach=round(100*len(q)/n,1),med=round(float(np.median(T)),1),pts=[[round(float(v),2) for v in r] for r in t[::3]]+[[round(float(v),2) for v in t[-1]]]));print(S0[0],n,path[-1]['reach'],path[-1]['med'],len(t))
o=pd.read_csv('microplastics.csv',low_memory=False)
o=o[(o.medium=='Ocean water')&(o.unit=='pieces/m3')].copy();o['x']=o.longitude%360
o=o[o.latitude.between(0,60)&o.x.between(117,261)];o['j']=(o.latitude//2).astype(int).clip(0,29);o['i']=((o.x-117)//2).astype(int).clip(0,71)
g=o.groupby(['j','i']).measurement.agg(['median','size']).reset_index();g=g[ok[g.j,g.i]];g['sim']=(D[w1]*cal)[g.j,g.i]
from scipy.stats import spearmanr
print('obs',len(o),'cells',len(g),spearmanr(g['median'],g.sim));e=g[lon[g.i.to_numpy()]>=190];print('east',len(e),spearmanr(e['median'],e.sim));e5=g[g['size']>=5];print('n>=5',len(e5),spearmanr(e5['median'],e5.sim))
g['latitude']=lat[g.j.to_numpy()];g['longitude']=lon[g.i.to_numpy()];g[['latitude','longitude','median','size','sim']].round(4).to_csv('obs_compare.csv',index=False)
o[['date','latitude','longitude','measurement','sampling_method','reference']].to_csv('noaa_np_microplastics.csv',index=False)
# 4대 해류 유선
from math import cos,radians
def tr(x,y,n,b=1):
    o=[[x,y]]
    for _ in range(n):
        fx,fy=x-117.5,y-.5;i0,j0=int(fx),int(fy)
        if not(0<=i0<143 and 0<=j0<58):break
        a,bb=fx-i0,fy-j0;B=lambda q:(q[j0,i0]*(1-a)+q[j0,i0+1]*a)*(1-bb)+(q[j0+1,i0]*(1-a)+q[j0+1,i0+1]*a)*bb
        u,v=B(U),B(V);s=np.hypot(u,v)
        if s<.004:break
        x+=b*u/s*.5/cos(radians(y));y+=b*v/s*.5;o.append([x,y])
    return o
cur=[]
for nm,en,x,y,n in[('쿠로시오 해류','Kuroshio',123.5,20.5,75),('북태평양 해류','North Pacific',160,38,105),('캘리포니아 해류','California',232.5,42,45),('북적도 해류','North Equatorial',235,13,170)]:
    t=np.array(tr(x,y,n));sp1=np.hypot(U,V)[(t[:,1]).astype(int),(t[:,0]-117).astype(int)];cur.append(dict(name=nm,speed=round(float(sp1.mean()),2),max=round(float(sp1.max()),2),pts=t[::4].round(2).tolist()));print(nm,sp1.mean(),t[0],t[-1],len(t))
json.dump(dict(paths=path,currents=cur),open('routes.json','w'),ensure_ascii=False)
np.savez('grid.npz',Z=Z,ok=ok,area=area,lat=lat,lon=lon)
thr=30.  # 집적 영역으로 칠하는 기준(kg/km2): 시뮬레이터 표시용으로 정한 값
json.dump(dict(cal_kg=float(cal),base_outflow=300,years=15,zone_threshold=round(thr,2),micro_k=float(kf),spearman_all=[round(float(spearmanr(g['median'],g.sim)[0]),2),len(g)],spearman_east=[round(float(spearmanr(e['median'],e.sim)[0]),2),len(e)],n_obs=len(o),sources=[dict(name=q[0],lon=q[1],lat=q[2],w=q[3]) for q in SRC]),open('meta.json','w'),ensure_ascii=False,indent=1)
