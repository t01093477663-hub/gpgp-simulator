"""[1단계-c] 입자 추적 시뮬레이션: 관측 평균 해류 + 바람 가중치에 따른 에크만 유속 + 난류 확산"""
import numpy as np,time
F=np.load('field.npz');U,V,UE,VE,sea,E=[F[q] for q in('U','V','UE','VE','sea','E')]
ny,nx=U.shape;X0,Y0=117,0
# name, lon,lat,weight(만톤, Jambeck 2015 중앙값)
# 출발점과 비중(만 톤/년). 중국·필리핀 합계는 Jambeck et al.(2015) 범위의 중앙값, 중국 내 배분과 한국·일본 값은 가정
SRC=[('중국 창장강 하구',123,31.5,130),('중국 주장강 하구',118.5,22.3,60),('중국 황해 연안',121.5,35,52.5),('필리핀',122.5,15.5,51.5),('일본',140.5,35,4),('한국',129.5,35.2,2)]
DT=2*86400.;TL=6*86400. 
def run(ws,N=6000,yrs=15,seed=0,ekman=1.,K=None,paths=False):
    r=np.random.default_rng(seed);nw=len(ws);w=np.repeat(np.asarray(ws,float),N)
    p=np.array([s[3] for s in SRC]);p=p/p.sum();si=np.tile(r.choice(len(SRC),N,p=p),nw)
    x=np.array([s[1] for s in SRC])[si]+r.normal(0,1,N*nw);y=np.array([s[2] for s in SRC])[si]+r.normal(0,1,N*nw)
    al=np.ones(N*nw,bool);st=int(yrs*365.25*86400/DT);H=np.zeros((nw,ny,nx));A=np.zeros((nw,ny,nx));wi=np.repeat(np.arange(nw),N)
    snaps=[]
    for t in range(st):
        i=np.clip((x-X0).astype(int),0,nx-1);j=np.clip((y-Y0).astype(int),0,ny-1)
        # bilinear
        fx=np.clip(x-X0-.5,0,nx-1.001);fy=np.clip(y-Y0-.5,0,ny-1.001);i0=fx.astype(int);j0=fy.astype(int);a=fx-i0;b=fy-j0
        B=lambda q:(q[j0,i0]*(1-a)+q[j0,i0+1]*a)*(1-b)+(q[j0+1,i0]*(1-a)+q[j0+1,i0+1]*a)*b
        uu=B(U)+(w-1)*ekman*B(UE);vv=B(V)+(w-1)*ekman*B(VE)
        k=np.clip(E[j,i]/2*TL*.5,300,4000) if K is None else K   # eddy diffusivity
        sg=np.sqrt(2*k*DT)
        dx=(uu*DT+sg*r.normal(size=x.size))/(111320*np.cos(np.radians(y)));dy=(vv*DT+sg*r.normal(size=x.size))/110540
        X,Yy=x+dx,y+dy
        out=(Yy<0)|(X>=X0+nx)|(Yy>=ny)
        ii=np.clip((X-X0).astype(int),0,nx-1);jj=np.clip(Yy.astype(int),0,ny-1)
        g=sea[jj,ii]&(X>=X0)|out
        x=np.where(g,X,x);y=np.where(g,Yy,y)
        dead=out&al;al&=~out;x=np.where(al,x,200);y=np.where(al,y,20)
        if t%5==0:
            ii=(x-X0).astype(int);jj=y.astype(int);kk=(wi*ny+jj)*nx+ii
            h=np.bincount(kk[al],minlength=nw*ny*nx).reshape(nw,ny,nx);H+=h;A+=h*(t*DT/86400/365.25)
        if t%5==0 and paths: snaps.append(np.stack([x,y]).astype('f4'))
    return H*5*DT/86400/365.25/N,A*5*DT/86400/365.25/N,al.reshape(nw,N).mean(1),snaps,si
