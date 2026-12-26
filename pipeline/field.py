"""1도 격자 평균 해류(표류부이) + 에크만 유속(ERA5) 만들기"""
import numpy as np
g=np.load('gdp.npz');e=np.load('era.npz')
nx,ny=145,60 # lon 117..262, lat 0..60 (cell centres +.5)
X0,Y0=117,0
ix=np.floor(g['lon']-X0).astype(int);iy=np.floor(g['lat']-Y0).astype(int)
u,v=g['u'],g['v'];ok=(ix>=0)&(ix<nx)&(iy>=0)&(iy<ny)&(np.abs(u)<3)&(np.abs(v)<3)
k=iy[ok]*nx+ix[ok];u=u[ok].astype(float);v=v[ok].astype(float)
n=np.bincount(k,minlength=nx*ny).reshape(ny,nx)
f=lambda a:np.bincount(k,a,minlength=nx*ny).reshape(ny,nx)
S=lambda a:sum(np.roll(np.roll(a,i,0),j,1)*w for i,j,w in[(0,0,4),(1,0,2),(-1,0,2),(0,1,2),(0,-1,2),(1,1,1),(1,-1,1),(-1,1,1),(-1,-1,1)])
sea=n>=25
c=np.maximum(S(n),1);U=S(f(u))/c;V=S(f(v))/c
E=(S(f(u*u))+S(f(v*v)))/c-U*U-V*V
U*=sea;V*=sea
lat=np.arange(ny)+Y0+.5;lon=np.arange(nx)+X0+.5
def itp(a):
    a=a.reshape(240,121);o=np.empty((ny,nx));la=e['lat']
    A=a if la[0]<la[-1] else a[:,::-1];la=np.sort(la)
    T=np.array([np.interp(lat,la,A[i]) for i in range(240)])
    for j in range(ny):o[j]=np.interp(lon,e['lon'],T[:,j])
    return o
tx,ty,ws,wu,wv=[itp(e[q]) for q in('tx','ty','s','u','v')]
F=2*7.2921e-5*np.sin(np.radians(np.maximum(lat,5)))[:,None]
H=50.;UE=ty/(1025*F*H);VE=-tx/(1025*F*H)
np.savez('field.npz',U=U,V=V,UE=UE,VE=VE,sea=sea,E=E,ws=ws,wu=wu,wv=wv,n=n,lat=lat,lon=lon)
if __name__=='__main__':
    print('sea',sea.sum(),'max',np.hypot(U,V).max(),'UE',np.abs(VE[10:]).mean(),'EKE',E[sea].mean())
    for nm,(a,b,c_,d) in dict(kuroshio=(28,36,128,142),npc=(35,43,170,210),california=(25,38,235,242),nec=(10,16,140,200)).items():
        s=np.s_[a:b,c_-X0:d-X0];m=sea[s];print(nm,U[s][m].mean().round(3),V[s][m].mean().round(3),np.hypot(U,V)[s][m].max().round(2))
