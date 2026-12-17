"""Panoramax'tan levha kutulu düz (360 olmayan) sokak fotoğrafları: sokak/<ülke>/<id>.jpg + etiket.json"""
import json,urllib.request,urllib.parse,sys,os,random,io
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
OUT=r"C:/sign_training/levha/sokak"
B=dict(tr=(26,36,44.5,42),de=(7,47.5,14.5,54.5),fr=(-1.5,43,7,50),it=(7,38,18,46),es=(-9,36.5,3,43),pl=(15,49.5,23.5,54.5),se=(11.5,55.5,20,65),gb=(-5,50.2,1.5,57),nl=(4,51.5,7,53.4),be=(2.8,49.8,6,51.4),ro=(21,44,29,48),gr=(20.5,35,27,41),us1=(-124,32,-103,49),us2=(-103,26,-67,47),no=(5,58,12,64),cz=(12.5,48.8,18.5,50.9),hu=(16.5,46,22.5,48.3),bg=(22.7,41.4,28.3,44),pt=(-9.3,37,-6.8,42),ch=(6.2,46,10.3,47.6),at=(10,46.6,17,48.8),ie=(-10,51.6,-6,55),rs=(19,42.4,22.6,46),hr=(13.6,42.6,19,46.3),ua=(23,46.5,38,52),fi=(21.5,60,30,66),dk=(8.2,54.7,12.6,57.6))
def get(u,raw=False):
    for k in range(3):
        try:
            d=urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"sign-dataset/1.0"}),timeout=60).read()
            return d if raw else json.loads(d)
        except Exception: pass
def one(f,c):
    p=f["properties"]; fov=(p.get("pers:interior_orientation") or {}).get("field_of_view")
    a=p.get("annotations") or []
    if fov and fov>150: return
    so=(p.get("pers:interior_orientation") or {}).get("sensor_array_dimensions")
    bx=[]
    for x in a:
        s={k["key"]:k["value"] for k in x["semantics"]}
        if "osm|traffic_sign" not in s: continue
        q=np.array(x["shape"]["coordinates"][0]); bx.append((*q.min(0).tolist(),*q.max(0).tolist(),s["osm|traffic_sign"]))
    if not bx or not so or so[0]>so[1]*2.5: return
    d=get(f["assets"]["sd"]["href"],True)
    if not d: return
    im=cv2.imdecode(np.frombuffer(d,np.uint8),1)
    if im is None or im.shape[1]<900: return
    k=1280/max(im.shape[:2]); 
    if abs(im.shape[1]/im.shape[0]-so[0]/so[1])>.05: return
    if k<1: im=cv2.resize(im,None,fx=k,fy=k,interpolation=cv2.INTER_AREA)
    s=im.shape[1]/so[0]; cv2.imwrite(f"{OUT}/{c}/{f['id']}.jpg",im,[1,92])
    return f["id"],dict(b=[[round(v*s,1) for v in b[:4]]+[b[4]] for b in bx],wh=[im.shape[1],im.shape[0]],lic=next((l.get("title","") for l in f["links"] if l["rel"]=="license"),""),col=f["collection"])
def ulke(c,n,tries=60):
    os.makedirs(f"{OUT}/{c}",exist_ok=True); x0,y0,x1,y1=B[c]; out={}; cols={}; R=random.Random(hash(c)%999+int(n))
    j=f"{OUT}/{c}/etiket.json"
    if os.path.exists(j): out=json.load(open(j))
    with ThreadPoolExecutor(8) as ex:
        for t in range(tries):
            if len(out)>=n: break
            w=.6 if t<tries*.6 else 2.5; x=R.uniform(x0,x1-w*.5); y=R.uniform(y0,y1-w*.5)
            r=get("https://api.panoramax.xyz/api/search?"+urllib.parse.urlencode({"bbox":f"{x:.3f},{y:.3f},{x+w:.3f},{y+w:.3f}","limit":400}))
            fs=[f for f in (r or {}).get("features",[]) if (f["properties"].get("annotations")) and f["id"] not in out]; R.shuffle(fs); pick=[]
            for f in fs:
                if cols.get(f["collection"],0)<max(6,n//12): cols[f["collection"]]=cols.get(f["collection"],0)+1; pick.append(f)
            for q in ex.map(lambda f:one(f,c),pick[:n//3+8]):
                if q: out[q[0]]=q[1]
    json.dump(out,open(j,"w")); print(c,len(out),sum(len(v["b"]) for v in out.values()),flush=True)
if __name__=="__main__":
    for c in (sys.argv[2].split(",") if len(sys.argv)>2 else B): ulke(c,int(sys.argv[1]))
