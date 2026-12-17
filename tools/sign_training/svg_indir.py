import sys,os,re,time,urllib.request; sys.path[:0]=[r"C:/sign_training/levha"]; sys.path.append(r"C:/sign_training/pylib")
from commons import api,on
import resvg_py,cv2,numpy as np
D=r"C:/sign_training/levha/svg"
def indir(names,d):
    os.makedirs(f"{D}/{d}",exist_ok=True); names=[n for n in names if n.endswith(".svg") and not os.path.exists(f"{D}/{d}/{n}")]
    for i in range(0,len(names),50):
        r=api(action="query",titles="|".join("File:"+n for n in names[i:i+50]),prop="imageinfo",iiprop="url|extmetadata",iiextmetadatafilter="LicenseShortName")
        for p in r["query"]["pages"].values():
            if "imageinfo" not in p: print("yok",p.get("title")); continue
            ii=p["imageinfo"][0]; n=p["title"][5:].replace(" ","_")
            for k in range(6):
                try:
                    b=urllib.request.urlopen(urllib.request.Request(ii["url"],headers={"User-Agent":"sign-icon-fetch/1.0"}),timeout=60).read(); break
                except urllib.error.HTTPError as e: time.sleep(2+4*k)
            else: print("hata",n); continue
            open(f"{D}/{d}/{n}","wb").write(b); open(f"{D}/{d}/lisans.txt","a",encoding="utf8").write(n+"\t"+ii.get("extmetadata",{}).get("LicenseShortName",{}).get("value","?")+"\n"); time.sleep(.12)
def ciz(path,size=96):
    b=bytes(resvg_py.svg_to_bytes(svg_path=path,width=size)); return cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_UNCHANGED)
def kolaj(d,names,out,pre,T=84,n=18):
    ce=[]
    for x in names:
        c=np.full((T+14,T+4,3),225,np.uint8)
        try:
            im=ciz(f"{D}/{d}/{x}",T*2)
            if im.shape[2]==3: im=np.dstack([im,np.full(im.shape[:2],255,np.uint8)])
            s=T/max(im.shape[:2]); im=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA); h,w=im.shape[:2]; a=im[:,:,3:]/255.; c[:h,:w]=im[:,:,:3]*a+c[:h,:w]*(1-a)
        except Exception as e: print(x,e)
        cv2.putText(c,x[len(pre):-4][:15],(1,T+11),0,.36,(0,0,200),1,cv2.LINE_AA); ce.append(c)
    while len(ce)%n: ce.append(np.full_like(ce[0],255))
    cv2.imwrite(out,np.vstack([np.hstack(ce[i:i+n]) for i in range(0,len(ce),n)]))
if __name__=="__main__":
    tr=[n for n in on("Turkey_road_sign_") if re.match(r"Turkey_road_sign_(T|TT|B|P|YB|YBT|YBTT)-",n)]
    indir(tr,"tr"); L=sorted(x for x in os.listdir(D+"/tr") if x.endswith(".svg"))
    kolaj("tr",[x for x in L if re.match(r".*sign_(T|TT)-",x)],D+"/../k_tr1.png","Turkey_road_sign_"); kolaj("tr",[x for x in L if not re.match(r".*sign_(T|TT)-",x)],D+"/../k_tr2.png","Turkey_road_sign_")
