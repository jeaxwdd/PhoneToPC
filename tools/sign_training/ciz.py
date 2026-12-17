"""levha/cizim/<sinif>/*.png (egitim) ve server/signs/<sinif>.png (simge)"""
import os,sys,glob,shutil,numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from esle import CLASSES,SPEEDS
L=r"C:/sign_training/levha/"; SG=r"../../server/signs/"
F="C:/Windows/Fonts/"
def font(n,s,v=None):
    f=ImageFont.truetype(F+n,s)
    if v: f.set_variation_by_name(v)
    return f
FS=[("bahnschrift.ttf","SemiBold"),("bahnschrift.ttf","Bold Condensed"),("bahnschrift.ttf","SemiBold SemiCondensed"),("arialbd.ttf",None),("ariblk.ttf",None),("tahomabd.ttf",None),("verdanab.ttf",None)]
def yazi(d,xy,t,n,v,h,w,fill):
    """t, yuksekligi h olacak, w'den genisse daraltilir"""
    f=font(n,400,v); b=f.getbbox(t); im=Image.new("L",(b[2]-b[0],b[3]-b[1])); ImageDraw.Draw(im).text((-b[0],-b[1]),t,font=f,fill=255)
    ww=min(w,im.width*h/im.height); im=im.resize((max(1,int(ww)),int(h)),Image.LANCZOS)
    d._image.paste(Image.new("RGBA",im.size,fill),(int(xy[0]-im.width/2),int(xy[1]-h/2)),im)
def hiz(v,fi=0,zemin="white",kal=.12,S=512,yh=.40):
    im=Image.new("RGBA",(S,S)); d=ImageDraw.Draw(im); d.ellipse((2,2,S-3,S-3),fill="white"); e=S*.012; d.ellipse((e,e,S-e,S-e),fill="#D3131F"); k=S*kal; d.ellipse((k,k,S-k,S-k),fill=zemin)
    yazi(d,(S/2,S/2),str(v),*FS[fi],S*yh*(.82 if v>=100 else 1),S*(1-2*kal)*(.80 if v>=100 else .74),"#111111"); return im
def abd(v,ust=("SPEED","LIMIT"),fi=0,zemin="white",alt=None):
    W,H=480,600; im=Image.new("RGBA",(W,H)); d=ImageDraw.Draw(im); d.rounded_rectangle((0,0,W-1,H-1),34,fill=zemin); d.rounded_rectangle((11,11,W-12,H-12),26,outline="black",width=11)
    y=95
    for t in ust: yazi(d,(W/2,y),t,*FS[fi],82,W*.80,"black"); y+=115
    yazi(d,(W/2,420 if len(ust)==2 else 330),str(v),*FS[fi],235,W*.74,"black")
    if alt: yazi(d,(W/2,530),alt,*FS[fi],70,W*.6,"black")
    return im
TR={"curve_right":"T-1a","curve_left":"T-1b","curves_right":"T-2a","curves_left":"T-2b","steep":"T-3a T-3b","narrow":"T-4a","narrow_right":"T-4b","narrow_left":"T-4c","moving_bridge":"T-5","quay":"T-6","bumpy":"T-7","slippery":"T-8","gravel":"T-9","rocks":"T-10","crosswalk_ahead":"T-11","children":"T-12","cyclists":"T-13","cattle":"T-14a","wild_animals":"T-14b","road_works":"T-15","signals":"T-16","airport":"T-17","side_wind":"T-18","two_way":"T-19","danger":"T-20 T-36","crossroad":"T-21","side_road":"T-22a T-23a","roundabout_ahead":"T-24","level_crossing":"T-25","train":"T-26","ice":"T-37","queue":"T-38","tram":"T-39","sharp_curve":"T-33a",
"give_way":"TT-1","stop":"TT-2","give_oncoming":"TT-3","no_entry":"TT-4","no_vehicles":"TT-5","no_motor":"TT-6 TT-18 TT-19","no_motorcycle":"TT-7 TT-9","no_bicycle":"TT-8","no_truck":"TT-10a","no_bus":"TT-10b","no_pedestrian":"TT-12","no_tractor":"TT-15","no_dangerous":"TT-16a TT-16b TT-17","max_width":"TT-20","max_height":"TT-21","max_length":"TT-22","max_axle":"TT-23","max_weight":"TT-24","min_distance":"TT-25","no_right":"TT-26a","no_left":"TT-26b","no_uturn":"TT-26c","no_overtaking":"TT-27","no_overtaking_truck":"TT-28","no_horn":"TT-30","other":"T-32 T-35 TT-11 TT-13 TT-14"}
try: from tr2 import TR2,US2; TR.update(TR2)
except ImportError: US2={}
def oku(p): return Image.open(p).convert("RGBA")
def sari(im,r):
    """beyaz zemin sari olur (Isvec, Finlandiya, Polonya, Yunanistan...)"""
    a=np.array(im).astype(np.float32); ren=np.array(r,np.float32); a[:,:,:3]*=1-(1-ren/255)*(a[:,:,:3].min(2,keepdims=True)/255); return Image.fromarray(a.astype(np.uint8))
if __name__=="__main__":
    C=L+"cizim/"; shutil.rmtree(C,ignore_errors=True); [os.remove(p) for p in glob.glob(SG+"*.png")]; simge={}
    def ekle(k,im,ad,s=False):
        assert k in CLASSES,k; os.makedirs(C+k,exist_ok=True); x=im.copy(); x.thumbnail((256,256),Image.LANCZOS); x.save(C+f"{k}/{ad}.png")
        if s or k not in simge: simge[k]=im
    for v in SPEEDS:
        for fi in range(len(FS)):
            for j,(z,kal,yh) in enumerate((("white",.12,.40),("white",.16,.36),("#FFD31A",.17,.36))): ekle(f"speed_{v}",hiz(v,fi,z,kal,yh=yh),f"c{fi}{j}")
    for v in range(5,90,5):
        for fi in range(6):
            ekle(f"us_speed_{v}",abd(v,fi=fi),f"c{fi}")
            ekle("other",abd(v,(),fi,"#FFC512","MPH"),f"tavsiye{v}_{fi}")
            if v>=30: ekle("other",abd(v,("MINIMUM",),fi),f"min{v}_{fi}")
            if v>=30: ekle("other",abd(v,("NIGHT",),fi,"#222222") if 0 else abd(v,("TRUCKS",),fi),f"trk{v}_{fi}")
    for k,l in TR.items():
        for i,c in enumerate(l.split()):
            p=L+f"png/tr/Turkey_road_sign_{c}.png"
            if not os.path.exists(p): print("yok",c); continue
            im=oku(p); ekle(k,im,"tr"+c)
            if c[0]=="T" and k not in("stop","no_entry","sharp_curve"): ekle(k,sari(im,(255,214,30)),"sari"+c)
    for k,l in US2.items():
        for c in l.split():
            p=L+f"png/us/MUTCD_{c.strip('*')}.png"
            if not os.path.exists(p): print("yok",c); continue
            im=oku(p); 
            if "*" in c: im=ImageOps.mirror(im)
            ekle(k,im,"us"+c.replace("*","m"))
            if k in("us_children","us_crosswalk_ahead","us_cyclists"):     # floresan sari-yesil / sari
                for j,q in enumerate(((190,245,20),(255,205,20))):
                    a=np.array(im); m=(a[:,:,:3].max(2)>150)&(a[:,:,3]>200)&(a[:,:,2]<120); a[m,:3]=q; ekle(k,Image.fromarray(a),f"fl{j}"+c.replace("*","m"))
    isci=np.array(oku(L+"png/tr/Turkey_road_sign_T-15.png")); g=(isci[:,:,:3].max(2)<110)&(isci[:,:,3]>200); ys,xs=np.where(g); isci=Image.fromarray(np.dstack([np.zeros((*g.shape,3),np.uint8),(g*255).astype(np.uint8)])).crop((xs.min(),ys.min(),xs.max()+1,ys.max()+1))
    for i,t in enumerate([None,"ROAD WORK AHEAD","ROAD WORK 500 FT","ROAD CLOSED AHEAD","DETOUR AHEAD","ONE LANE ROAD AHEAD","WORK ZONE","FLAGGER AHEAD"]):   # ABD: turuncu = calisma
        im=Image.new("RGBA",(512,512)); d=ImageDraw.Draw(im); q=lambda r:[(256,256-r),(256+r,256),(256,256+r),(256-r,256)]; d.polygon(q(255),fill="#F47B20"); d.line(q(236)+[(256,20)],fill="black",width=10)
        if t is None: x=isci.resize((250,int(250*isci.height/isci.width)),Image.LANCZOS); im.alpha_composite(x,(256-x.width//2,256-x.height//2))
        else:
            w=t.split(); w=w if len(w)<4 else [w[0],w[1],w[2]+" "+w[3]]
            for j,k in enumerate(w): yazi(d,(256,256+(j-(len(w)-1)/2)*78),k,"arialbd.ttf",None,58,250 if len(w)>1 and j!=1 else 330,"black")
        ekle("us_road_works",im,f"is{i}")
    import random; r=random.Random(5); AD="Merzifon Samsun Ankara Istanbul Izmir Merkez Centrum Sud Nord Paris Lyon Berlin Roma Milano EXIT 24 Lisboa Madrid Osijek Zagreb Sofia Athina Main St Broadway Hwy 101 North Downtown Airport Kayseri Adana Bursa Plovdiv Wien Praha".split()
    for i in range(260):        # yon tabelalari, yol ve cikis levhalari: adi yok
        w=r.choice([300,420,512,512]); h=r.choice([110,160,230,330,430]); 
        if r.random()<.2: w,h=r.choice([120,160]),r.choice([400,512])
        z,y=r.choice([("#0B5DAA","white")]*4+[("#00713D","white")]*3+[("white","#111")]*3+[("#FFD21F","#111"),("#8A4B1E","white"),("#2F9BE0","white"),("#F57C00","#111")])
        im=Image.new("RGBA",(w,h)); d=ImageDraw.Draw(im); d.rounded_rectangle((0,0,w-1,h-1),r.choice([4,18,30]),fill=z,outline=y,width=r.choice([0,6,9])); n=max(1,round(h/r.choice([75,100,130])))
        ok=r.random()<.6; sol=r.random()<.5; tw=w*(.62 if ok else .84); cx=w*(.62 if ok and sol else .38 if ok else .5)
        for k in range(n): yazi(d,(cx,h*(k+.5)/n),r.choice(AD) if r.random()<.85 else str(r.randint(1,400)),*FS[r.randrange(7)],min(64,h/n*.5),tw,y)
        if ok:
            x=w*.15 if sol else w*.85; a=r.choice([(0,-1),(1,0),(-1,0),(0,1),(.7,-.7),(-.7,-.7)]); q=min(w*.11,h*.36); m=h/2
            d.line((x-a[0]*q,m-a[1]*q,x+a[0]*q*.5,m+a[1]*q*.5),fill=y,width=max(4,int(q*.35))); d.polygon([(x+a[0]*q,m+a[1]*q),(x-a[1]*q*.6,m+a[0]*q*.6),(x+a[1]*q*.6,m-a[0]*q*.6)],fill=y)
        ekle("other",im,f"yon{i}")
    for i in range(40):         # serit bitisi, cizgili engel levhalari
        w,h=r.choice([(150,450),(220,440),(450,130),(300,300)]); im=Image.new("RGBA",(w,h),r.choice(["#FFC400","white","#FFC400"])); d=ImageDraw.Draw(im); c=r.choice(["black","black","#D3131F"]); b=r.choice([40,60,80]); y=r.choice([-1,1])
        for k in range(-900,1400,b*2): d.polygon([(k,0),(k+b,0),(k+b+y*h,h),(k+y*h,h)],fill=c)
        ekle("other",im,f"cizgi{i}")
    from ek import yap
    for k,im in yap(lambda c:oku(L+f"png/tr/Turkey_road_sign_{c}.png"),hiz).items(): simge[k]=im
    p=L+"png/us/MUTCD_R1-1.png"
    if os.path.exists(p): simge["stop"]=oku(p)
    for k,im in simge.items():
        if k!="other": im=im.crop(im.getbbox()); im.thumbnail((144,144),Image.LANCZOS); im.save(SG+k+".png",optimize=True)
    print("simgesiz:",[c for c in CLASSES[2:] if c not in simge])
    import json,subprocess; json.dump({"classes":CLASSES,"names":{}},open(SG+"signs.json","w")); subprocess.run([sys.executable,"-X","utf8",SG+"../../tools/gen_signs.py"],check=True)
