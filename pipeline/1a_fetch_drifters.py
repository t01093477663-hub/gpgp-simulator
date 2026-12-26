"""[1단계-a] NOAA 표류부이(6시간 간격) 관측에서 북태평양 구간만 내려받기"""
import urllib.request as u, numpy as np, time
from numcodecs import Blosc
from concurrent.futures import ThreadPoolExecutor as P
b='https://noaa-oar-hourly-gdp-pds.s3.amazonaws.com/experimental/gdp6h_ragged_dec24.zarr/'
N=48840300
def g(a):
    n,i,dt=a
    for t in range(4):
        try: return np.frombuffer(Blosc().decode(u.urlopen(b+f'{n}/{i}',timeout=60).read()),dt)
        except Exception as e: err=e; time.sleep(1)
    raise err
def arr(n,c,dt):
    with P(24) as p: return np.concatenate(list(p.map(g,[(n,i,dt) for i in range(-(-N//c))])))[:N]
lon=arr('lon',190783,'<f8');lat=arr('lat',190783,'<f8')
rs=g(('rowsize',0,'<i4')); tr=np.repeat(np.arange(len(rs)),rs)
l=lon%360
m=(lat>-5)&(lat<65)&(l>110)&(l<265)
out=dict(lon=l[m].astype('f4'),lat=lat[m].astype('f4'),tr=tr[m].astype('i4'));del lon,lat
out['t']=arr('time',190783,'<f8')[m]
out['u']=arr('ve',381565,'<f4')[m];out['v']=arr('vn',381565,'<f4')[m]
out['d']=arr('drogue_status',763130,'|i1')[m]
np.savez('gdp.npz',**out);print('gdp',m.sum(),len(np.unique(out['tr'])))
