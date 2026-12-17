import os,sys,time,cv2,numpy as np
sys.path.insert(0,os.path.dirname(__file__))
from veri import *
if __name__!='__mp_main__':
    import torch,torch.nn as nn,torch.nn.functional as F
    class B(nn.Module):
        def __init__(s,i,o,st):
            super().__init__(); s.a=nn.Conv2d(i,o,3,st,1,bias=False); s.b=nn.BatchNorm2d(o); s.c=nn.Conv2d(o,o,3,1,1,bias=False); s.d=nn.BatchNorm2d(o); s.s=nn.Sequential(nn.Conv2d(i,o,1,st,bias=False),nn.BatchNorm2d(o)) if st>1 or i!=o else nn.Identity()
        def forward(s,x): return F.relu(s.d(s.c(F.relu(s.b(s.a(x)))))+s.s(x))
    def ag(n): return nn.Sequential(nn.Conv2d(3,24,3,2,1,bias=False),nn.BatchNorm2d(24),nn.ReLU(),B(24,48,1),B(48,96,2),B(96,96,1),B(96,192,2),B(192,192,1),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.2),nn.Linear(192,n))
    def duz(x): return torch.from_numpy(x).permute(0,3,1,2).flip(1).float().div_(255)     # BGR -> RGB 0..1
    def degerlendir(m,ayrinti=False):
        V=np.load(D+"x_val.npy",mmap_mode="r"); z=np.load(D+"y_val.npz"); y=z["y"]; o=z["ok"]; m.eval(); P=[]
        with torch.no_grad():
            for i in range(0,len(y),512): P.append(m(duz(np.stack([cv2.resize(v,(Z,Z),interpolation=cv2.INTER_AREA) for v in V[i:i+512]])).to(next(m.parameters()).device)).cpu().argmax(1).numpy())
        P=np.concatenate(P); t=(P==y)[o]; s=o&(y>1)
        if ayrinti:
            for k in np.unique(y): a=o&(y==k); u,c=np.unique(P[a],return_counts=True); j=np.argsort(-c)[:4]; print(CLASSES[k],int(a.sum()),round(float((P[a]==k).mean()),3),[(CLASSES[u[q]],int(c[q])) for q in j if u[q]!=k])
        return round(float(t.mean()),4),round(float((P==y)[s].mean()),4),round(float((P[s]==0).mean()),4)

if __name__=="__main__":
    import torch_directml,multiprocessing as mp
    dk=float(sys.argv[1]); ad=sys.argv[2]; BS=256; dev=torch_directml.device(); torch.set_num_threads(2)
    Q=mp.Queue(16); W=[mp.Process(target=isci,args=(t,Q,BS),daemon=True) for t in range(5)]; [w.start() for w in W]
    m=ag(len(CLASSES)); devam=len(sys.argv)>3
    if devam: m.load_state_dict(torch.load(sys.argv[3],weights_only=True))
    m.to(dev); ps=[p for p in m.parameters()]; mom=[torch.zeros_like(p) for p in ps]; e={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    Q.get(); t0=son=time.time(); i=0; LR=.06 if devam else .2
    print("basladi",len(var),"cizimli",len(CIZ),flush=True)
    while (g:=(time.time()-t0)/60/dk)<1:
        lr=LR*min(1,(i+1)/300)*(.5+.5*np.cos(np.pi*g))+1e-4
        x,y=Q.get(); m.train(); z=F.log_softmax(m(duz(x).to(dev)),1); t=torch.full((len(y),len(CLASSES)),.05/len(CLASSES)); t[range(len(y)),y]+=.95
        l=-(z*t.to(dev)).sum(1).mean(); l.backward()
        with torch.no_grad():
            for p,b in zip(ps,mom):
                d=p.grad if p.ndim==1 else p.grad+5e-4*p
                b.mul_(.9).add_(d); p.add_(b,alpha=-lr); p.grad=None
        i+=1
        if i%20==0:
            for k,v in m.state_dict().items(): v=v.detach().cpu(); e[k]=e[k]*.96+v*.04 if v.dtype.is_floating_point else v.clone()
        if i in(50,200) : print(i,"adim",round(time.time()-t0,1),"sn kayip",round(l.item(),3),flush=True)
        if time.time()-son>180: son=time.time(); c=ag(len(CLASSES)); c.load_state_dict(e); c.to(dev); print(round((son-t0)/60),"dk adim",i,"kayip",round(l.item(),3),"val",degerlendir(c),flush=True); torch.save(e,D+ad+".sd")
    m=ag(len(CLASSES)); m.load_state_dict(e); m.to(dev); print("SON",i,degerlendir(m,True)); torch.save(e,D+ad+".sd"); [w.terminate() for w in W]
