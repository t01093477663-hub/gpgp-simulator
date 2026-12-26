import numpy as np,sys
from concurrent.futures import ProcessPoolExecutor as P
from sim import run
W=[round(.2*i,1) for i in range(11)]
def f(s): H,A,al,_,_=run(W,5000,seed=s);return H,A,al
if __name__=='__main__':
    with P(4) as p:
        q=p.submit(run,[1.],12000,15,99,1.,None,True)
        r=list(p.map(f,range(4)))
        H,A,al=[sum(z)/4 for z in zip(*r)];np.savez('sim.npz',H=H,A=A,al=al,W=W)
        _,_,_,sn,si=q.result();np.savez('paths.npz',p=np.array(sn),si=si)
