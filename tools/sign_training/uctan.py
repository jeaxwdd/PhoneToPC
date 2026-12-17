"""Uctan uca: sunucunun kendi SignDetector'i ile sokak fotograflari (3 bakis), dogru sinif orani"""
import sys,os,json,glob,collections,cv2,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,r"../../server")
from esle import sinif; import signs; from signs import SignDetector,CLASSES
S=r"C:/sign_training/levha/sokak/"
class Det:
    def __init__(s,*a): s.x1,s.y1,s.x2,s.y2,s.conf,s.cls=a
def iou(a,b):
    w=min(a[2],b[2])-max(a[0],b[0]); h=min(a[3],b[3])-max(a[1],b[1]); i=max(0,w)*max(0,h); return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-9)
d=SignDetector(Det,"auto"); C=collections.defaultdict(collections.Counter); yan=[]; fazla=collections.Counter(); B=collections.defaultdict(lambda:[0,0,0]); kare=0; KOL=[]
for j in glob.glob(S+"*/etiket.json"):
    c=os.path.basename(os.path.dirname(j))
    if len(sys.argv)>1 and c not in sys.argv[1].split(","): continue
    for i,v in json.load(open(j)).items():
        im=cv2.imread(S+c+"/"+i+".jpg"); s=960/max(im.shape[:2]); im=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)[:,:,::-1]; h,w=im.shape[:2]; R=[]; kare+=1
        for k in range(3):
            d.count=k*d.EVERY; R+=[((q.x1*w,q.y1*h,q.x2*w,q.y2*h),q.sign) for q in d.add(np.ascontiguousarray(im))]
        for q,pp in R:
            if pp.argmax()>1 and pp.max()>.55:
                x1,y1,x2,y2=map(int,q); m=(x2-x1)//6+1; ce=np.full((104,130,3),255,np.uint8); kk=im[max(0,y1-m):y2+m,max(0,x1-m):x2+m,::-1]; f=88/max(kk.shape[:2]); kk=cv2.resize(kk,None,fx=f,fy=f); ce[:kk.shape[0],:kk.shape[1]]=kk
                cv2.putText(ce,CLASSES[pp.argmax()][:17]+" %d"%(pp.max()*100),(1,100),0,.36,(0,0,200),1,cv2.LINE_AA); KOL.append(ce)
        ok=set()
        for b in v["b"]:
            g=[x*s for x in b[:4]]; e=[n for n,(q,_) in enumerate(R) if iou(g,q)>.35]; ok|=set(e); ul,_,ad=b[4].partition(":")
            ad=ad.replace("[","-").replace("]",""); k=None if b[4] in("yes","maxspeed") or ad[:1]=="M" else sinif("fr" if ul=="FR" else "x",ad if ul.isupper() and len(ul)==2 else b[4]); boy=min(4,int(max(g[2]-g[0],g[3]-g[1])//12))*12
            if not e: C[c]["yok"]+=1; B[boy][0]+=1; continue
            p=sum(R[n][1] for n in e)/len(e); t=int(p.argmax()); pr=float(p[t]); C[c]["bul"]+=1; B[boy][1]+=1
            if k is None or k=="other": C[c]["adsiz"]+=1; C[c]["adsiza_ad"]+=t>1 and pr>.55; continue
            son="dogru" if CLASSES[t]==k and pr>.55 else "kararsiz" if pr<=.55 or t<2 else "yanlis"; C[c][son]+=1; B[boy][2]+=son=="dogru"
            if son=="yanlis": yan.append((c,k,CLASSES[t],round(pr,2),i,[round(x) for x in g]))
        for n,(q,p) in enumerate(R):
            if n not in ok and p.argmax()>1 and p.max()>.55: fazla[CLASSES[p.argmax()]]+=1
print("kare",kare); [print(c,dict(x)) for c,x in C.items()]; T=sum(C.values(),collections.Counter()); print("TOPLAM",dict(T)); print({k:B[k] for k in sorted(B)}); print("yanlis",collections.Counter((a,b) for _,a,b,*_ in yan).most_common(30)); print("etiketsiz okunan",fazla.most_common(20)); json.dump(yan,open(S+"yanlis.json","w"))

import random; random.Random(2).shuffle(KOL); KOL=KOL[:120]
while len(KOL)%12: KOL.append(np.full((104,130,3),255,np.uint8))
cv2.imwrite(S+"okunan.png",np.vstack([np.hstack(KOL[i:i+12]) for i in range(0,len(KOL),12)]))
