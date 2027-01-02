"""Run from the repository root with python retinq_browser/build.py."""
import base64, hashlib, io, json, os, shutil, sys, tarfile, tempfile, threading
from pathlib import Path
from urllib.request import urlopen

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import numpy as np
from retinq_web.app import homepage,lab

def runtime(out):
    with urlopen('https://registry.npmjs.org/onnxruntime-web/1.22.0',timeout=60) as response:
        meta=json.load(response)['dist']
    with urlopen('https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.22.0.tgz',timeout=180) as response:
        data=response.read()
    if meta['integrity']!='sha512-'+base64.b64encode(hashlib.sha512(data).digest()).decode():
        raise ValueError('Runtime package integrity mismatch')
    with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as archive:
        for name in ['ort.wasm.min.js','ort-wasm-simd-threaded.mjs','ort-wasm-simd-threaded.wasm']:
            (out/name).write_bytes(archive.extractfile('package/dist/'+name).read())
        for member in archive.getmembers():
            if member.isfile() and member.name.lower().startswith(('package/license','package/thirdpartynotices')):
                (out/Path(member.name).name).write_bytes(archive.extractfile(member).read())

def page(out):
    digest=hashlib.sha256((out/'g.onnx').read_bytes()).hexdigest()
    reports=[lab.report([a,b],None) for a in range(5) for b in range(5)]
    p=homepage(True)
    i=p.index("let resp=await fetch('/predict'")
    j=p.index('render(r);current=r;',i)
    p=p[:i]+'let r=await devicePair();'+p[j:]
    script=(HERE/'live.js').read_text(encoding='utf8')
    prefix='<script src="/device/ort.wasm.min.js"></script>\n<script>\nconst reports='+json.dumps(reports)+',modelHash="'+digest+'";\n'+script+'\n'
    p=p.replace('<script>',prefix,1)
    p=p.replace('Images are sent to this server for processing.', 'Both photos stay in this browser. The first comparison downloads the model and runtime.').replace('Recorded validation grades only. No patient photographs are included.', 'Live on this device Â· Photos stay in your browser. The example uses saved grades.').replace('Upload pair','Choose two photos').replace('Upload two views','Compare on this device').replace('Uploaded pair','On-device pair').replace('Holdout performance','Python holdout performance').replace('Research only.', 'Browser preprocessing may differ from the Python evaluation. Research only.').replace('<button class="primary" id="demo">','<button id="demo">').replace('<button id="open">','<button class="primary" id="open">')
    if '/predict' in p or 'devicePair()' not in p or 'Images are sent' in p: raise ValueError('Unexpected RetinQ page version')
    (out/'index.html').write_text(p,encoding='utf8')

def export(out):
    import torch, onnx, inspect
    from torch import nn
    from retinq_demo.model import tensor,explain
    from retinq_ui.inference import load,example,prepare
    model=load()
    pair,expected,ref=example()
    if list(expected)!=[3,0] or ref!=4:raise ValueError('Wrong validation example')
    frames=[prepare(x) for x in pair]
    def convert(x):
        return tensor(x,False).unsqueeze(0).cpu()
    offset=convert(np.zeros_like(frames[0]))[:,:,:1,:1].clone()
    slope=(convert(np.full_like(frames[0],255))[:,:,:1,:1]-offset)/255
    heads=[m for m in model.modules() if isinstance(m,nn.Linear) and m.out_features==5 and m.in_features==512]
    pools=[m for m in model.modules() if isinstance(m,nn.AdaptiveAvgPool2d)]
    if len(heads)!=1 or len(pools)!=1:raise ValueError('Expected global average pooling and a 512-to-5 classifier. Review retinq_demo/model.py.')
    class Browser(nn.Module):
        def __init__(self):
            super().__init__()
            self.net=model
            self.register_buffer('offset',offset)
            self.register_buffer('slope',slope)
        def forward(self,pixels):
            x=pixels.permute(0,3,1,2)*self.slope+self.offset
            y=self.net(x)
            if isinstance(y,(tuple,list)):y=y[0]
            maps=torch.nn.functional.conv2d(saved[-1],heads[0].weight[:,:,None,None])
            return torch.softmax(y,dim=1),torch.relu(maps)
    saved=[]
    wrapper=Browser().eval()
    references=[]
    for frame in frames:
        scores,cam=explain(model,convert(frame))
        references.append((np.array(scores),np.array(cam)))
    handle=pools[0].register_forward_pre_hook(lambda m,inputs:saved.append(inputs[0]))
    try:
        for frame,(scores,cam) in zip(frames,references):
            sample=torch.from_numpy(frame.copy()).float().unsqueeze(0)
            torch.testing.assert_close(sample.permute(0,3,1,2)*slope+offset,convert(frame),atol=2e-5,rtol=1e-5)
            with torch.no_grad():pred,maps=wrapper(sample)
            np.testing.assert_allclose(pred[0].numpy(),scores,atol=1e-4)
            heat=maps[0,int(scores.argmax())].numpy()
            np.testing.assert_allclose(heat/max(float(heat.max()),1e-10),cam,atol=.003)
        opts={'dynamo':False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
        torch.onnx.export(wrapper,sample,str(out/'g.onnx'),input_names=['pixels'],output_names=['scores','maps'],opset_version=17,**opts)
        onnx.checker.check_model(str(out/'g.onnx'))
    finally:
        handle.remove()
    return pair,frames,references

def verify(out,values):
    from playwright.sync_api import sync_playwright
    from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
    pair,frames,refs=values
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self,*a,**k):super().__init__(*a,directory=str(out),**k)
        extensions_map={**SimpleHTTPRequestHandler.extensions_map,'.mjs':'text/javascript','.wasm':'application/wasm','.js':'text/javascript'}
        def end_headers(self):
            from retinq_browser.policy import CSP
            self.send_header('Content-Security-Policy',CSP)
            super().end_headers()
        def do_GET(self):
            if self.path.startswith('/device/'):self.path=self.path[7:]
            super().do_GET()
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as http, sync_playwright() as pw:
        threading.Thread(target=http.serve_forever,daemon=True).start()
        url='http://127.0.0.1:'+str(http.server_port)
        opts={'channel':'msedge'} if os.name=='nt' else {'executable_path':shutil.which('chromium')}
        browser=pw.chromium.launch(**opts)
        try:
            tab=browser.new_page()
            tab.route('**/*',lambda r:r.continue_() if r.request.url.startswith(url+'/') and r.request.method=='GET' else r.abort())
            tab.on('pageerror',lambda e:print('Browser error',e))
            tab.goto(url)
            for frame,(scores,cam) in zip(frames,refs):
                result=tab.evaluate("async s=>infer(Float32Array.from(atob(s),c=>c.charCodeAt(0)))",base64.b64encode(frame.tobytes()).decode())
                np.testing.assert_allclose(result['scores'],scores,atol=.0003)
                heat=np.array(result['map']).reshape(12,12)
                np.testing.assert_allclose(heat/max(heat.max(),1e-10),cam,atol=.004)
            tab.click('#open')
            for i,data in enumerate(pair):
                ext='png' if data.startswith(b'\x89PNG') else 'jpeg'
                tab.locator('input[type=file]').nth(i).set_input_files({'name':f'view{i}.{ext}','mimeType':'image/'+ext,'buffer':data})
            tab.click('#compare')
            tab.locator("#result #reset, #notice:not(:empty)").first.wait_for(state="visible", timeout=120000)
            result=tab.evaluate("()=>current && [current.grades,current.images.every(x=>!!x[1]),atob(current.pdf).startsWith('%PDF-')]")
            if result!=[[3,0],True,True]:raise RuntimeError(f'Browser validation mismatch {result}. '+tab.inner_text('#notice'))
            print('PASS | browser views 3 and 0 | overlays | PDF | matching model scores on identical pixels')
        finally:
            browser.close()
            http.shutdown()

def main():
    if not (ROOT/'models/resnet18-384/best.pt').is_file():sys.exit('Missing models/resnet18-384/best.pt')
    target=HERE/'public'
    if target.exists():sys.exit('Move retinq_browser/public aside before rebuilding.')
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        out=Path(tmp)/'public';out.mkdir()
        print("Checking G checkpoint and PyTorch export...",flush=True)
        values=export(out)
        print("Fetching ONNX Runtime Web 1.22.0...",flush=True)
        runtime(out)
        page(out)
        print("Checking scores, maps and original views in a local browser...",flush=True)
        verify(out,values)
        out.rename(target)
    print('Verified local build in retinq_browser/public. No Git or Render changes made.')
if __name__=='__main__':main()

