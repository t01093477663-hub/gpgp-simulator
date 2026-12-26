"""[1단계-b] ERA5 10 m 바람 20년(2002-2021) 평균과 바람 응력 내려받기"""
import urllib.request as u, numpy as np, time
from numcodecs import Blosc
from concurrent.futures import ThreadPoolExecutor as P
b='https://storage.googleapis.com/gcp-public-data-arco-era5/ar/1959-2022-6h-240x121_equiangular_with_poles_conservative.zarr/'
def g(k,dt='<f4'):
    for t in range(4):
        try: return np.frombuffer(Blosc().decode(u.urlopen(b+k,timeout=60).read()),dt)
        except Exception as e: err=e; time.sleep(1)
    raise err
lat=g('latitude/0','<f8');lon=g('longitude/0','<f8');lsm=g('land_sea_mask/0.0').reshape(240,121)
# 2002-2021, two 2-day blocks per month
import datetime as D
idx=[(D.date(y,mo,d)-D.date(1959,1,1)).days*4//8 for y in range(2002,2022) for mo in range(1,13) for d in(6,21)]
def f(i):
    a=g(f'10m_u_component_of_wind/{i}.0.0').reshape(8,240,121);v=g(f'10m_v_component_of_wind/{i}.0.0').reshape(8,240,121)
    s=np.hypot(a,v);cd=(0.75+0.067*s)*1e-3   # Garratt 1977
    return np.stack([a.mean(0),v.mean(0),s.mean(0),(1.22*cd*s*a).mean(0),(1.22*cd*s*v).mean(0)])
with P(24) as p: r=np.mean(list(p.map(f,idx)),0)
np.savez('era.npz',lat=lat,lon=lon,lsm=lsm,u=r[0],v=r[1],s=r[2],tx=r[3],ty=r[4]);print('era',len(idx),r[2].mean())
