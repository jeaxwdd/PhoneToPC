import json,urllib.request,urllib.parse,sys
def api(**p):
    u="https://commons.wikimedia.org/w/api.php?"+urllib.parse.urlencode(dict(p,format="json"))
    return json.load(urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"sign-icon-fetch/1.0"}),timeout=60))
def on(onek):
    c={}
    while True:
        r=api(action="query",list="allimages",aiprefix=onek,ailimit=500,**c)
        yield from (i["name"] for i in r["query"]["allimages"])
        if "continue" not in r: return
        c=r["continue"]
if __name__=="__main__":
    for p in sys.argv[1:]: l=list(on(p)); print("==",p,len(l)); print(" | ".join(x[len(p):] for x in l))
