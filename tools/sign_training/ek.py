"""Cizimi indirilmeyen simgeler: kendi basit cizimlerimiz"""
from PIL import Image,ImageDraw,ImageFont
import numpy as np
W="#FFFFFF"; M="#00428F"; K="#111111"
def bos(S=512): im=Image.new("RGBA",(S,S)); return im,ImageDraw.Draw(im)
def daire(): im,d=bos(); d.ellipse((1,1,510,510),fill=M); d.ellipse((10,10,501,501),outline=W,width=10); return im,d
def kare(ic=False):
    im,d=bos(); d.rounded_rectangle((1,1,510,510),36,fill=M); d.rounded_rectangle((12,12,499,499),28,outline=W,width=9)
    if ic: d.rectangle((90,90,422,422),fill=W)
    return im,d
def beyaz(im):      # siyah sekil -> beyaz, geri kalan saydam
    a=np.array(im.convert("RGBA")).astype(int); g=a[:,:,:3].max(2); o=np.zeros(a.shape,np.uint8); o[:,:,:3]=255; o[:,:,3]=np.clip((90-g)*4,0,255)*(a[:,:,3]>200); return Image.fromarray(o)
def glif(im,ch,s,renk,xy=(256,256)): ImageDraw.Draw(im).text(xy,ch,font=ImageFont.truetype("C:/Windows/Fonts/seguisym.ttf",s),fill=renk,anchor="mm")
def serit(im,renk,w=46): ImageDraw.Draw(im).line((90,470,422,42),fill=renk,width=w)
def yap(oku,hiz):
    o={}; im,d=daire(); d.rectangle((228,200,284,420),fill=W); d.polygon([(256,70),(150,225),(362,225)],fill=W); o["go_straight"]=im
    im,d=bos(); d.ellipse((1,1,510,510),fill=K); d.ellipse((12,12,499,499),fill=W)
    x=np.array(hiz(50)); x=x[95:417,95:417]; x=Image.fromarray(np.where(x[:,:,:1].repeat(4,2)<200,np.array([130,130,130,255],np.uint8),np.array([255,255,255,0],np.uint8)).astype(np.uint8)); im.alpha_composite(x,(95,95))
    for k in range(-2,3): d.line((120+k*22,420+k*17,392+k*22,92+k*17),fill=K,width=9)
    o["end_speed"]=im
    def bolge(ic,son):
        im,d=bos(); im=Image.new("RGBA",(430,560)); d=ImageDraw.Draw(im); d.rounded_rectangle((0,0,429,559),26,fill=W,outline=K,width=8)
        ic=ic.resize((330,330),Image.LANCZOS)
        if son: a=np.array(ic); g=a[:,:,:3].mean(2).astype(np.uint8); g=(120+g*.5).clip(0,255).astype(np.uint8); a[:,:,0]=a[:,:,1]=a[:,:,2]=g; ic=Image.fromarray(a)
        im.alpha_composite(ic,(50,40)); d.text((215,470),"ZONE",font=ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf",110),fill="#888" if son else K,anchor="mm")
        if son: d.line((60,530,370,30),fill=K,width=34)
        return im
    o["zone_30"]=bolge(hiz(30),0); o["zone_30_end"]=bolge(hiz(30),1); o["zone_no_parking"]=bolge(oku("P-1"),0)
    b=beyaz(oku("TT-10b")).resize((512,512),Image.LANCZOS); im,d=daire(); im.alpha_composite(b); o["bus_lane"]=im
    im,d=kare(); im.alpha_composite(b); o["bus_stop"]=im
    for k in ("priority","priority_end"):
        im,d=bos(); p=lambda r:[(256,256-r),(256+r,256),(256,256+r),(256-r,256)]
        d.polygon(p(254),fill=K); d.polygon(p(243),fill=W); d.polygon(p(170),fill="#FFC400")
        if k[-1]=="d":
            for q in (-44,-22,0,22,44): d.line((150+q,370+q,362+q,142+q),fill=K,width=10)
        o[k]=im
    im,d=kare(); glif(im,"P",300,W,(165,256)); glif(im,"\u267F",230,W,(350,270)); o["parking_disabled"]=im
    im,d=kare(True); d.pieslice((130,130,382,400),180,360,fill=K); d.rectangle((130,262,382,422),fill=K); d.polygon([(215,422),(297,422),(268,262),(244,262)],fill=W); o["tunnel"]=im
    im,d=kare(); d.rounded_rectangle((100,170,300,290),14,fill=W); d.polygon([(300,230),(390,180),(390,280)],fill=W); d.rectangle((185,290,215,430),fill=W)
    for k in (0,1,2): d.arc((330-k*0,150-k*30,440+k*25,310+k*30),-45,45,fill=W,width=12)
    o["speed_camera"]=im
    a=np.array(oku("T-21").resize((512,int(512*oku("T-21").height/oku("T-21").width)),Image.LANCZOS)); a[(a[:,:,:3].max(2)<150)&(a[:,:,3]>200),:3]=255; im=Image.fromarray(a); d=ImageDraw.Draw(im); h=im.height
    d.pieslice((176,h*.60,336,h*.60+170),180,360,fill=K); d.rectangle((130,h*.60+80,382,h*.60+92),fill=K); o["bump"]=im
    return o
