import os,sys,time,glob,cv2,numpy as np
sys.path.insert(0,os.path.dirname(__file__)); from esle import CLASSES
D=r"C:/sign_training/levha/"; Z=64; cv2.setNumThreads(1)
def warp(im,r,s,sh,rot,per,border=cv2.BORDER_REPLICATE,out=Z):
    h,w=im.shape[:2]; c=np.array([[-1,-1],[1,-1],[1,1],[-1,1]],np.float32)
    a=np.deg2rad(r.uniform(-rot,rot)); R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]],np.float32)
    k=r.uniform(*s); asp=np.exp(r.uniform(-.18,.18)); q=(c*(k*asp,k/asp))@R.T+r.uniform(-per,per,(4,2))+r.uniform(-sh,sh,(1,2))
    M=cv2.getPerspectiveTransform(((c+1)/2*(w,h)).astype(np.float32),((q+1)/2*out).astype(np.float32))
    return cv2.warpPerspective(im,M,(out,out),flags=cv2.INTER_LINEAR,borderMode=border)
def ton(im,r):
    x=im.astype(np.float32)/255
    if r.random()<.75: x=np.clip(x,0,1)**r.choice([r.uniform(.5,1),r.uniform(1,2.2)])
    if r.random()<.75: x=x*r.uniform(.35,1.35)+r.uniform(-.06,.12)
    if r.random()<.5: x=x*r.uniform(.8,1.2,3).astype(np.float32)
    if r.random()<.3: m=x.mean(2,keepdims=True); x=m+(x-m)*r.uniform(.2,1.5)
    if r.random()<.15: x=x+r.uniform(0,.35)*(np.linspace(r.random()>.5,r.random()>.5,Z,dtype=np.float32)[:,None,None] if r.random()<.5 else np.linspace(0,1,Z,dtype=np.float32)[None,:,None])
    return np.clip(x,0,1)
def boz(im,r):
    if r.random()<.55:
        n=int(r.uniform(11,52)); im=cv2.resize(cv2.resize(im,(n,n),interpolation=cv2.INTER_AREA),(Z,Z),interpolation=cv2.INTER_LINEAR)
    if r.random()<.2:
        n=int(r.integers(3,8)); k=np.zeros((n,n),np.float32); cv2.line(k,tuple(int(v) for v in r.integers(0,n,2)),(n-1-n//2,n//2),1); im=cv2.filter2D(im,-1,k/max(1,k.sum()))
    x=ton(im,r)
    if r.random()<.5: x=x+r.normal(0,r.uniform(.005,.06),x.shape)
    im=(np.clip(x,0,1)*255).astype(np.uint8)
    if r.random()<.3: im=cv2.imdecode(cv2.imencode(".jpg",im,[1,int(r.integers(25,80))])[1],1)
    if r.random()<.12:
        a,b=r.integers(0,Z,2); w,h=r.integers(6,26,2); im[a:a+h,b:b+w]=r.integers(0,255,3)
    return im
X=np.load(D+"x_train.npy",mmap_mode="r"); q=np.load(D+"y_train.npz"); Y=q["y"].copy(); ok=q["ok"]
CIZ={}
for i,c in enumerate(CLASSES):
    for p in glob.glob(D+f"cizim/{c}/*.png"):
        a=cv2.imread(p,cv2.IMREAD_UNCHANGED)
        if a is None: continue
        if a.ndim==2: a=cv2.cvtColor(a,cv2.COLOR_GRAY2BGR)
        if a.shape[2]==3: a=np.dstack([a,np.full(a.shape[:2],255,np.uint8)])
        ys,xs=np.where(a[:,:,3]>30); b=a[ys.min():ys.max()+1,xs.min():xs.max()+1]      # gercek kirpimlar gibi kareye gerilir
        a=b.astype(np.float32); a[:,:,:3]*=a[:,:,3:]/255; CIZ.setdefault(i,[]).append(cv2.resize(a,(160,160),interpolation=cv2.INTER_AREA))
idx={k:np.where((Y==k)&ok)[0] for k in range(len(CLASSES))}; NONE=idx[0]
var=[k for k in range(len(CLASSES)) if len(idx[k]) or k in CIZ]
W=np.array([min(len(idx[k]),700)**.5 if k>1 else 60 for k in var],float)
for j,k in enumerate(var):
    if k in CIZ: W[j]=max(W[j],22)
W[[var.index(1)]]=max(150,W[var.index(1)])
W/=W.sum()
def sentetik(k,r):
    a=CIZ[k][r.integers(len(CIZ[k]))]; bg=X[r.choice(NONE)] if r.random()<.7 else np.full((80,80,3),r.integers(0,255,3),np.uint8)
    b=warp(bg,r,(1.1,2.2),.2,180,.1).astype(np.float32); f=warp(a,r,(.62,.98),.12,9,.07,cv2.BORDER_CONSTANT)
    fg=f[:,:,:3]*r.uniform(.45,1.0)+f[:,:,3:]*r.uniform(0,.12)      # boya solgun, siyah tam siyah degil
    return np.clip(b*(1-f[:,:,3:]/255)+fg,0,255).astype(np.uint8)
def ornek(r):
    k=var[r.choice(len(var),p=W)]; n=len(idx[k])
    if k in CIZ and (n==0 or r.random()<(.15 if n>300 else .5)): im=sentetik(k,r)
    else: im=warp(X[idx[k][r.integers(n)]],r,(.85,1.45) ,.1,8,.05)
    return boz(im,r),k
def isci(t,Q,BS):
    r=np.random.default_rng(t+int(time.time()))
    while True: a=[ornek(r) for _ in range(BS)]; Q.put((np.stack([x[0] for x in a]),np.array([x[1] for x in a])))
