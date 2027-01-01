"""Local integration check. Only sends the example to the loopback address."""
import base64,json,os
from urllib.request import Request,build_opener,ProxyHandler,HTTPRedirectHandler
from retinq_ui.inference import example

class LocalOnly(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise RuntimeError("Redirect refused")

if __name__=="__main__":
    url="http://127.0.0.1:"+str(int(os.getenv("PORT","8512")))
    client=build_opener(ProxyHandler({}),LocalOnly())
    with client.open(url+"/health",timeout=10) as resp:
        info=json.load(resp)
    if info.get("mode")!="inference":
        raise RuntimeError("Start the local server with RETINQ_UPLOADS=1 first.")
    pair,expected,ref=example()
    req=Request(url+"/predict",data=b"".join(pair),headers={"Content-Type":"application/octet-stream","X-First":str(len(pair[0])),"X-RetinQ":"local"})
    with client.open(req,timeout=180) as resp:
        r=json.load(resp)
    if r["grades"]!=expected or expected!=[3,0] or ref!=4 or r["ref"] is not None:
        raise ValueError("Unexpected validation result")
    if len(r["images"])!=2 or not all(len(v)==2 and all(x and x.startswith("data:image/png;base64,") for x in v) for v in r["images"]):
        raise ValueError("Missing image or overlay")
    if not base64.b64decode(r["pdf"]).startswith(b"%PDF-"):
        raise ValueError("Missing PDF")
    print("PASS | HTTP views 3 and 0 | G_max 3 | local reference 4 | two overlays | PDF")
