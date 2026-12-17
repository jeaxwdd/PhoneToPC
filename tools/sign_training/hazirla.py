import zipfile,cv2,numpy as np,sys,os; from concurrent.futures import ThreadPoolExecutor; import threading
sys.path.insert(0,os.path.dirname(__file__)); from esle import *
D=r"C:/sign_training/levha/"; cv2.setNumThreads(1); Z=80
for sp in ("train","val"):
    J=[]
    for c in ("fr","de","be","nl"):
        for n in zipfile.ZipFile(D+f"veri/{c}/{sp}.zip").namelist():
            if n.lower().endswith((".jpg",".jpeg",".png",".webp")):
                k=sinif(c,n.split("/")[-2])
                if k: J.append((c,n,CLASSES.index(k)))
    X=np.lib.format.open_memmap(D+f"x_{sp}.npy","w+",np.uint8,(len(J),Z,Z,3)); ok=np.zeros(len(J),bool); L=threading.local()
    def f(i):
        c,n,_=J[i]
        if not hasattr(L,"z"): L.z={}
        z=L.z.get(c) or L.z.setdefault(c,zipfile.ZipFile(D+f"veri/{c}/{sp}.zip"))
        im=cv2.imdecode(np.frombuffer(z.read(n),np.uint8),1)
        if im is not None and min(im.shape[:2])>=8: X[i]=cv2.resize(im,(Z,Z),interpolation=cv2.INTER_AREA if min(im.shape[:2])>Z else cv2.INTER_LINEAR); ok[i]=1
    with ThreadPoolExecutor(8) as e: list(e.map(f,range(len(J))))
    np.savez(D+f"y_{sp}.npz",y=np.array([j[2] for j in J]),ok=ok,c=np.array([j[0] for j in J])); X.flush()
    y=np.array([j[2] for j in J]); print(sp,len(J),ok.sum(),{CLASSES[k]:int((y==k).sum()) for k in np.unique(y)})
