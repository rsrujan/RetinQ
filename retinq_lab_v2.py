"""Save at D:/RetinQ/retinq_lab_v2.py and run python retinq_lab_v2.py in the RetinQ venv."""
import base64, io, json, webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from threading import Lock
from PIL import Image
from retinq_ui.inference import load,example,predict

HOST="127.0.0.1"
PORT=8511
guard=Lock()
model=lru_cache(maxsize=1)(load)

def png(rgb):
    if rgb is None:
        return None
    stream=io.BytesIO()
    Image.fromarray(rgb).save(stream,"PNG")
    return "data:image/png;base64,"+base64.b64encode(stream.getvalue()).decode()

def report(grades, ref):
    """One-page PDF built from grade numbers only. No image data or filenames."""
    ink="0.05 0.14 0.19"
    accent="0.02 0.39 0.35"
    gray="0.26 0.35 0.4"
    labels=["No DR","Mild","Moderate","Severe","Proliferative"]
    a,b=grades
    g=max(a,b)
    ops=[]
    def box(x,y,w,h,color):
        ops.append(f"{color} rg {x} {y} {w} {h} re f")
    def text(x,y,s,size=12,color=ink,font=1):
        ops.append(f"BT {color} rg /F{font} {size} Tf {x} {y} Td ({s}) Tj ET")
    box(0,720,595,122,ink)
    text(42,784,"RetinQ   /   Two-view comparison",23,"1 1 1",2)
    text(42,747,"RESEARCH ONLY     /     "+("VALIDATION EXAMPLE" if ref is not None else "UPLOADED PAIR"),11,"0.42 0.92 0.81",2)
    text(42,673,"COMBINED MODEL OUTPUT",10,accent,2)
    text(42,632,f"Grade {g}   /   {labels[g]}",26,ink,2)
    for i,label in enumerate(labels):
        x=42+i*103
        box(x,556,98,53,accent if i==g else "0.91 0.95 0.95")
        color="1 1 1" if i==g else ink
        text(x+8,587,str(i),13,color,2)
        text(x+8,568,label,10,color)
    for i,(key,val) in enumerate([("View 1",f"{a}  /  {labels[a]}"),("View 2",f"{b}  /  {labels[b]}"),("Absolute grade difference",str(abs(a-b))),("Reference grade",str(ref) if ref is not None else "Unavailable")]):
        y=510-i*39
        text(42,y,key,12,gray)
        text(315,y,val,12,ink,2)
        box(42,y-11,510,1,"0.86 0.91 0.92")
    text(42,336,"How to read these results",16,ink,2)
    for j,line in enumerate(["G_max keeps the higher grade from two ResNet18 predictions at 384 px.",
                            "The gap describes disagreement. Agreement cannot guarantee accuracy.",
                            "Grad-CAM shows relative activation for a class. It cannot confirm lesion location.",
                            "Image quality and whether both photographs show the same eye are unverified."]):
        text(42,305-j*23,line,11,gray)
    box(42,101,510,81,"0.91 0.96 0.95")
    text(57,150,"Research demonstration only",13,accent,2)
    text(57,126,"Do not use this report for diagnosis, treatment or screening decisions.",11,ink)
    text(42,52,"RetinQ Lab    /    G_max    /    Epoch 4",10,gray)
    content="\n".join(ops)+"\n"
    objects=["<< /Type /Catalog /Pages 2 0 R >>","<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>","<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
        f"<< /Length {len(content)} >>\nstream\n{content}endstream"]
    doc="%PDF-1.4\n"
    offsets=[]
    for i,obj in enumerate(objects,1):
        offsets.append(len(doc))
        doc+=f"{i} 0 obj\n{obj}\nendobj\n"
    start=len(doc)
    doc+="xref\n0 7\n0000000000 65535 f \n"+"".join(f"{n:010} 00000 n \n" for n in offsets)
    doc+=f"trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n"
    return base64.b64encode(doc.encode("ascii")).decode("ascii")

def analyze(raw,cut):
    ref=None
    if not raw:
        pair,expected,ref=example()
    else:
        pair=(raw[:cut],raw[cut:])
    r=predict(model(),*pair)
    grades=[v["grade"] for v in r["views"]]
    if not raw and grades!=expected:
        raise ValueError("Validation predictions differ from saved results.")
    return dict(pdf=report(grades,ref),grades=grades,ref=ref,images=[[png(v["rgb"]),png(v["overlay"])] for v in r["views"]])

class Handler(BaseHTTPRequestHandler):
    def reply(self,obj,status=200):
        html=isinstance(obj,str)
        data=(obj if html else json.dumps(obj)).encode()
        self.send_response(status)
        self.send_header("Content-Type",("text/html" if html else "application/json")+"; charset=utf-8")
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Frame-Options","DENY")
        self.send_header("Content-Security-Policy","default-src 'none'; img-src data: blob:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'")
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if self.path!="/" or self.headers.get("Host")!=f"{HOST}:{PORT}":
            return self.reply({},404)
        self.reply(PAGE)
    def do_POST(self):
        if (self.path!="/predict" or self.headers.get("Host")!=f"{HOST}:{PORT}"
            or self.headers.get("Origin")!=f"http://{HOST}:{PORT}" or self.headers.get("X-RetinQ")!="local"):
            return self.reply({"error":"Open the local RetinQ page."},403)
        try:
            n=int(self.headers.get("Content-Length","-1"))
            cut=int(self.headers.get("X-First","-1"))
            if (n,cut)!=(0,0) and not (0<cut<=20971520 and 0<n-cut<=20971520):
                raise ValueError("Choose two files up to 20 MiB each.")
            raw=self.rfile.read(n)
            if len(raw)!=n:
                raise ValueError("Incomplete upload.")
            with guard:
                result=analyze(raw,cut)
        except Exception as exc:
            print("Comparison failed:",exc)
            return self.reply({"error":"Comparison failed. Check the two images and the terminal for details."},400)
        self.reply(result)

PAGE=r'''
<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RetinQ Lab | Two-view research</title>
<style>
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 75% 0,#0e222d,transparent 55%),#070e15;color:#edf5fa;font:15px/1.55 'Segoe UI',Arial,sans-serif;min-height:100vh;--a:#61eed2;--line:#243846;--muted:#a0b3c1}header{border-bottom:1px solid var(--line);background:#08121bde}main,nav,footer{width:min(1170px,93%);margin:auto}nav,.row,.brand,.actions{display:flex;align-items:center;gap:14px;flex-wrap:wrap}nav{height:80px;gap:32px}.brand{font-size:26px;font-weight:700;letter-spacing:-1px;gap:9px}.brand span,i{color:var(--a);font-style:normal}button,.btn,select{cursor:pointer;font:inherit;font-weight:600;color:inherit;background:#122331;border:1px solid #304656;border-radius:10px;padding:11px 18px;transition:.18s}button:hover,.btn:hover,select:hover{border-color:var(--a);color:var(--a)}button:disabled{opacity:.48;cursor:wait}button:focus-visible,a:focus-visible,input:focus-visible{outline:3px solid #92bcff}nav button{background:none;border:0;border-radius:0;height:100%;padding:0 4px;color:var(--muted);border-bottom:2px solid transparent}nav button.on{color:var(--a);border-color:var(--a)}.badge,.micro,.label{font:600 11px/1.6 Consolas,monospace;letter-spacing:1.4px;text-transform:uppercase;color:var(--a)}.badge{margin-left:auto;border-radius:20px;padding:6px 13px;background:#12302f;border:1px solid #23534d}.badge:before{content:"";display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--a);margin-right:9px;box-shadow:0 0 12px var(--a)}main{padding-top:32px}.panel{background:#0e1924;border:1px solid var(--line);border-radius:19px;overflow:hidden}.hero{position:relative;padding:52px;isolation:isolate;background:linear-gradient(110deg,#10212f,#0b1823 53%,#0d2830);min-height:392px;display:flex;align-items:center}.hero:before{content:'';position:absolute;inset:0;z-index:-2;background-image:linear-gradient(#77ffe708 1px,transparent 1px),linear-gradient(90deg,#77ffe708 1px,transparent 1px);background-size:32px 32px;mask-image:linear-gradient(90deg,transparent,#000)}canvas{position:absolute;right:2%;width:44%;top:50%;transform:translateY(-50%);z-index:-1}.hero article{max-width:56%}h1,h2,h3,p{margin:0}h1{font-size:clamp(38px,4.6vw,64px);letter-spacing:-.055em;line-height:1.06;margin:18px 0}h2{font-size:25px;letter-spacing:-.7px}h3{font-size:18px}p,.sub,footer{color:var(--muted)}p{max-width:630px}.hero p{max-width:470px;font-size:16px}.actions{margin:26px 0 14px}.primary{background:var(--a);color:#06231f;border-color:transparent}.primary:hover{background:#abffec;color:#03281f}.sub{font-size:13px}.row{justify-content:space-between}.space{margin:28px 0 15px}.metrics,.pair,.scale{display:grid;gap:14px;grid-template-columns:repeat(4,1fr)}.metric,.pad{padding:22px}.metric b{display:block;font-size:34px;letter-spacing:-1.4px;margin:4px 0;font-variant-numeric:tabular-nums}.label{color:#a5baca}.link{color:var(--a);border:0;background:none;padding:6px 0;font-weight:500}.pair{grid-template-columns:repeat(2,minmax(0,1fr))}footer{border-top:1px solid var(--line);margin-top:30px;padding:18px 0 32px;font-size:13px}.drop{cursor:pointer;display:grid;place-items:center;border:1px dashed #487078;background:#0c1e29;border-radius:14px;min-height:200px;padding:20px;text-align:center;gap:10px}.drop:hover,.drop:focus-within{border-color:var(--a)}.drop img{max-height:220px;max-width:100%}input[type=file]{max-width:100%}input{accent-color:var(--a)}[hidden]{display:none!important}.scale{grid-template-columns:repeat(5,1fr);gap:6px;margin:16px 0}.scale div{border-radius:8px;padding:8px 2px;text-align:center;background:#162733;font-size:13px;overflow-wrap:anywhere}.scale .active{background:var(--a);color:#052521;font-weight:700}.stage{position:relative;background:black;aspect-ratio:1;overflow:hidden;border-radius:14px;margin-top:14px;cursor:zoom-in;touch-action:pan-y}.stage img{position:absolute;inset:0;width:100%;transform-origin:var(--pos,50% 50%);transform:scale(var(--zoom,1))}.stage:focus{outline:2px solid var(--a)}.warning{color:#ffcb8f}.control{display:flex;gap:10px;align-items:center;flex-wrap:wrap}.bars{display:grid;gap:19px;margin:24px 0}.rail{height:8px;background:#213440;border-radius:5px;margin-top:6px}.rail div{height:100%;background:linear-gradient(90deg,#258c99,var(--a));border-radius:5px}.matrix{display:grid;grid-template-columns:repeat(6,1fr);gap:5px;align-items:center;text-align:center;margin:15px 0}.matrix button{padding:11px 2px;border-radius:6px;border:1px solid transparent}.matrix button:hover,.matrix button.sel{border-color:white;color:white}.matrix span{color:var(--muted);font-size:13px}#notice{padding:14px 0;color:#ffcd96}#notice:empty{display:none}#busy{color:var(--a);padding:22px 0}progress{accent-color:var(--a);width:100%}select{padding:8px}.hint{border-left:3px solid #ffbf74;padding-left:14px;margin-top:16px}
@media(max-width:850px){.hero{padding:30px}nav{gap:16px}.metrics{grid-template-columns:1fr 1fr}.hero article{max-width:60%}.badge{letter-spacing:.4px}.pad{padding:15px}}
@media(max-width:680px){nav{height:auto;padding-top:13px;gap:12px}nav button{height:44px;order:3;flex:1 1 40%}.badge{font-size:10px}.brand{font-size:22px}main{padding-top:16px}.hero{padding:24px;display:block}.hero article{max-width:none}canvas{position:relative;transform:none;display:block;margin:-20px auto -28px;width:92%;max-width:300px;right:auto}.pair{grid-template-columns:1fr}.actions{gap:8px}.actions button{flex-grow:1}.metric{padding:13px}.metric b{font-size:26px}.scale div{font-size:11px}.label{font-size:10px}.metrics{gap:8px}h2{font-size:21px}.row{gap:8px}.control input{width:112px}.pad{min-width:0}}
:root{color-scheme:dark}
body{background:radial-gradient(ellipse at 80% 0,#103037 0,transparent 52%),radial-gradient(ellipse at 0 60%,#101c30,transparent 55%),#060d14}
.panel{background:linear-gradient(125deg,#142837bb,#0b1721dc);backdrop-filter:blur(16px);box-shadow:inset 0 1px #bbffff08,0 12px 32px #02060926}
.hero{background:linear-gradient(112deg,#102333,#091824 54%,#0b2932)}
nav{height:65px}main{padding-top:20px}
.metric{transition:transform .2s,border-color .25s}.metric:hover{transform:translateY(-3px);border-color:#378781}
.hero:after{content:'';position:absolute;top:50%;right:8%;width:32%;aspect-ratio:1;translate:0 -50%;border:1px dashed #5effec42;border-radius:50%;pointer-events:none;animation:spin 42s linear infinite}
@keyframes spin{to{rotate:360deg}}@keyframes breathe{50%{filter:drop-shadow(0 0 15px #25cde344) brightness(1.15)}}
canvas{animation:breathe 5s ease-in-out infinite}
@keyframes rise{from{opacity:.1;transform:translateY(8px)}}@keyframes grow{from{transform:scaleX(0)}}
#result,#evidence,#upload{animation:rise .3s ease-out}.rail div{animation:grow .65s ease-out;transform-origin:left}
#busy{position:fixed;inset:0;background:#040b13ec;z-index:9;display:grid;place-content:center;text-align:center;gap:16px;padding:25px;backdrop-filter:blur(12px)}
.scanner{width:128px;height:128px;margin:auto;border-radius:50%;background:repeating-radial-gradient(circle,#64e7df55 0 1px,transparent 2px 14px),conic-gradient(transparent 66%,#52eed5a6);border:1px solid #54e2d2;animation:spin 1.65s linear infinite}
#result button,#result select{padding:8px 13px;font-size:14px}
#result .top{margin-bottom:15px}.desk{display:grid;grid-template-columns:244px minmax(0,1fr);gap:14px;align-items:start}
.summary{padding:19px}.grade{font-size:31px;font-weight:700;letter-spacing:-1px;margin:2px 0 12px}
.steps{display:grid;gap:5px}.steps div{display:flex;gap:12px;align-items:center;background:#1b2d3a99;padding:6px 10px;border-radius:7px;font-size:14px}.steps b{width:18px}.steps .chosen{background:var(--a);color:#05211d;font-weight:650}.steps .chosen:after{content:'✓';margin-left:auto}
.refs{margin:15px 0;padding:13px 0;border-block:1px solid var(--line)}.refs strong{display:block;font-size:21px}
#viewer{padding:15px;min-width:0}.toolbar{margin-bottom:15px}.toolbar,.toolbar .control{gap:8px}#adjust{display:flex;align-items:center;gap:6px;font-size:13px}#adjust input{width:clamp(90px,10vw,145px)}
#viewer .stage{margin:9px auto;cursor:ew-resize;touch-action:pan-y;max-width:100%;width:min(100%,max(280px,58vh));border:1px solid #294052}
.stage img{pointer-events:none;user-select:none;transform:none}
.mask{position:absolute;inset:0;overflow:hidden;pointer-events:none}
.marker{position:absolute;width:2px;height:100%;background:#b2fff0;top:0;pointer-events:none}
.marker:after{content:'↔';position:absolute;left:1px;top:50%;transform:translate(-50%,-50%);background:#071f2b;border-radius:50%;border:1px solid #8dffec;display:grid;place-items:center;width:32px;height:32px;color:#9effeb;font-size:19px}
.lens{position:absolute;width:39%;height:39%;border-radius:100%;border:2px solid #9effec;box-shadow:0 0 0 2000px #01061055;overflow:hidden;pointer-events:none;background:#000}
.lens img{max-width:none;width:100%}.lens .mask{overflow:visible}
#viewer.full,#viewer:fullscreen{position:fixed;inset:0;background:#061019;z-index:5;width:100%;height:100%;overflow:auto;border-radius:0}
#viewer.full .stage,#viewer:fullscreen .stage{width:min(100%,max(280px,74vh))}
#viewer[data-tool=lens] .stage{cursor:crosshair;touch-action:none}.tools button[aria-pressed=true]{color:#65ffe1;border-color:#52d5be;background:#113a3c}
#viewer .pair>div{min-width:0}.sub{color:#abbfcb}.hero .primary:hover{box-shadow:0 0 24px #59f4da44}
@media(max-width:1000px){.desk{grid-template-columns:1fr}.summary{padding:12px 16px;display:grid;grid-template-columns:1fr 1fr;align-items:center;gap:8px}.grade{margin:0;font-size:22px}.steps{grid-template-columns:repeat(5,1fr);grid-column:1/-1;grid-row:2}.steps div{justify-content:center;gap:2px;display:grid;text-align:center;padding:5px;font-size:12px;overflow-wrap:anywhere;min-width:0}.steps b{width:auto}.steps .chosen:after{display:none}.refs{margin:0;border:0;padding:0;justify-content:space-around}.summary p{grid-column:1/-1}}
@media(max-width:680px){nav{height:auto}.hero:after{display:none}#viewer{padding:10px}.toolbar{position:sticky;top:0;background:#0d1c28;z-index:2;padding:8px 0}.tools{width:100%}.steps div{font-size:10px;padding:3px 0}.summary{padding:10px}.refs .label{letter-spacing:0}.refs{gap:6px}.grade{font-size:19px}#result button,#result select{padding:8px;font-size:13px}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{animation:none!important;transition:none!important}}
</style>
<header><nav><div class="brand"><svg width="39" height="39" viewBox="0 0 40 40" fill="none" stroke="#61eed2" stroke-width="2.4"><circle cx="20" cy="20" r="16"/><path d="M6 20Q20 1 34 20Q20 39 6 20M25 25L36 36"/><circle cx="20" cy="20" r="5" fill="#61eed2"/></svg><div>Retin<span>Q</span></div></div><button id="lab" class="on">Image lab</button><button id="perf">Performance</button><div class="badge">Local research / V2</div></nav></header>
<main>
<section id="home">
<div class="panel hero"><article><div class="micro">Retinal imaging &nbsp; / &nbsp; ResNet18</div><h1>Two views.<br><i>One eye.</i></h1><p>Compare two retinal photographs, explore the model's grade for each view and inspect what influenced the predictions.</p>
<div class="actions"><button class="primary" id="demo">Run example &nbsp; &#8599;</button><button id="open">+ &nbsp; Upload pair</button></div><div class="sub">The validation example shows a known grading error.</div></article><canvas id="iris" width="960" height="960" aria-hidden="true"></canvas></div>
<div id="upload" hidden><div class="row space"><h2>Upload two views</h2><button class="link" id="clear">Clear files</button></div><p>Use two different, de-identified photographs of the same eye. JPEG or PNG, up to 20 MiB each.</p><br><div class="pair" id="fields"></div><div class="actions"><button class="primary" id="compare">Compare views &rarr;</button></div></div>
<div class="row space"><h2>Holdout performance</h2><button class="link" id="details">Explore results &rarr;</button></div><div class="metrics" id="overview"></div></section>
<div id="notice" role="alert"></div><div id="busy" hidden role="status"><div class="scanner"></div><h2>Comparing retinal views</h2><span>Preparing model inputs and Grad-CAM maps…</span></div>
<section id="result" hidden></section>
<section id="evidence" hidden><div class="row"><div><div class="micro">DeepDRiD &nbsp; / &nbsp; 200 eyes from 100 patients</div><h2>Holdout performance</h2></div><select id="rule" aria-label="Scoring rule"><option value="G">G_max · Two views</option><option value="E">E_v1 · First view</option></select></div><br><div class="metrics" id="numbers"></div><br><div class="pair">
<div class="panel pad"><h3>Recall by grade</h3><p class="sub">Correct predictions within each reference grade</p><div class="bars" id="bars"></div></div>
<div class="panel pad"><h3>Confusion matrix</h3><p class="sub">Rows show reference grades. Columns show predictions.</p><div id="matrix" class="matrix"></div><div id="cell" aria-live="polite"></div></div></div>
<div class="panel pad space"><h3>What the results mean</h3><p>G_max uses the higher of two predicted grades. It was the secondary comparison, selected for this demo after holdout review. E_v1 was primary. G_max correctly graded 5 of 10 grade 4 eyes and assigned one grade 4 eye to grade 0.</p><br><h3>View agreement on validation</h3><p>Separate validation data showed 108 correct results in 146 agreeing pairs and 26 in 54 disagreeing pairs. Five agreeing pairs missed by at least two grades. The gap is a measure of disagreement, not confidence.</p></div></section>
</main><footer class="row"><span>Research only. Do not use for diagnosis or care. Eye identity and image quality are unverified.</span><span>RetinQ &nbsp; / &nbsp; R. Srujan</span></footer>
<script>
const $=id=>document.getElementById(id), labels=['No DR','Mild','Moderate','Severe','Proliferative'];
const C={G:[[81,16,3,0,0],[2,12,4,0,0],[2,6,22,6,0],[0,0,5,26,5],[1,0,0,4,5]],E:[[82,5,12,1,0],[4,4,10,0,0],[4,4,18,8,2],[1,0,6,27,2],[1,0,2,4,3]]};
function metrics(k){let g=k==='G';return [['Accuracy',g?'73%':'67%',g?'146 / 200 eyes':'134 / 200 eyes'],['Macro F1',g?'0.637':'0.521','Across five grades'],['Weighted kappa',g?'0.881':'0.779','Quadratic weights'],['Large errors',g?'6':'23','Gap from label of 2+']].map(([t,n,s])=>'<div class="panel metric"><div class="label">'+t+'</div><b>'+n+'</b><div class="sub">'+s+'</div></div>').join('')}
$('overview').innerHTML=metrics('G');
function chart(){
let k=$('rule').value,m=C[k];$('numbers').innerHTML=metrics(k);
$('bars').innerHTML=m.map((r,i)=>{let n=r.reduce((a,b)=>a+b),v=100*r[i]/n;return '<div><div class="row"><span>'+i+' &nbsp; '+labels[i]+'</span><span>'+r[i]+' / '+n+' &nbsp; <i>'+v.toFixed(1)+'%</i></span></div><div class="rail"><div style="width:'+v+'%"></div></div></div>'}).join('');
let box=$('matrix');box.innerHTML='<span>↓ / →</span>'+labels.map((_,i)=>'<span>'+i+'</span>').join('');
m.forEach((r,i)=>{box.insertAdjacentHTML('beforeend','<span>'+i+'</span>');r.forEach((v,j)=>{let b=document.createElement('button');b.textContent=v;b.style.background=!v?'#142230':i===j?'#11645b':Math.abs(i-j)>1?'#853e38':'#524025';b.setAttribute('aria-label','Reference '+i+' predicted '+j+' count '+v);b.onclick=()=>{box.querySelectorAll('button').forEach(x=>x.classList.remove('sel'));b.classList.add('sel');$('cell').textContent='Reference '+i+' → predicted '+j+' for '+v+' of '+r.reduce((a,b)=>a+b)+' eyes.'};box.append(b)})});box.querySelectorAll('button')[20].click()}
$('rule').onchange=chart;chart();
function iris(){
let c=$('iris'),g=c.getContext('2d'),seed=17,R=()=>((seed=seed*16807%2147483647)/2147483647),tau=Math.PI*2;g.translate(480,480);
function ring(r,color,w=1,a=0,b=tau){g.beginPath();g.strokeStyle=color;g.lineWidth=w;g.arc(0,0,r,a,b);g.stroke()}
let bg=g.createRadialGradient(0,0,90,0,0,455);['#02121d','#145e67','#0a4759','#071f30','#0e403e00'].forEach((x,i)=>bg.addColorStop(i/4,x));g.fillStyle=bg;g.fillRect(-480,-480,960,960);
for(let j=0;j<4000;j++){let t=R()*tau,s=R(),a=109+R()*65,b=240+R()*68;g.beginPath();g.moveTo(a*Math.cos(t),a*Math.sin(t));for(let r=a+5;r<b;r+=6){let q=t+.017*Math.sin(r/26+8*t)+.009*R();g.lineTo(r*Math.cos(q),r*Math.sin(q))}g.lineWidth=R()*2;g.strokeStyle=['#87fbe537','#1ca2e84c','#07112380','#69ebff4f','#00121e9f'][j%5];g.stroke()}
for(let j=0;j<360;j++){g.rotate(tau/360);g.fillStyle=j%10?'#57aaaf88':'#94ffef';g.fillRect(334,0,j%10?7:18,2)}
ring(311,'#2ccac9',2);ring(327,'#5cb7c170');ring(371,'#4bffff54');ring(105,'#7fffff',2);
for(let j=0;j<4;j++){g.rotate(tau/4);ring(368,'#53eadc',5,.2,.7);ring(318,'#82fff1',4,1,1.3);g.fillStyle='#8fffee';g.fillRect(295,0,116,2)}
g.beginPath();g.arc(0,0,101,0,tau);g.fillStyle='#050f19';g.fill();ring(72,'#55bbbc66');ring(15,'#59ffe0',2);g.fillStyle='#62fff1';g.fillRect(-4,-4,8,8);
g.font='18px monospace';g.fillStyle='#92e3dd';g.fillText('384 PX',330,-175);g.fillText('02 / 02',-414,195)}
iris();
let current=null,files=[null,null],urls=[null,null],pending=false;
function show(perf){if(pending && !current)return;$('home').hidden=perf||!!current;$('result').hidden=perf||!current;$('evidence').hidden=!perf;$('lab').classList.toggle('on',!perf);$('perf').classList.toggle('on',perf);window.scrollTo(0,0);if(!perf&&current&&window.onresize)window.onresize()}
$('lab').onclick=()=>show(false);$('details').onclick=$('perf').onclick=()=>show(true);
$('open').onclick=()=>{$('upload').hidden=false;$('upload').scrollIntoView({block:'center'})};
function inputs(){files=[null,null];urls.forEach(u=>u&&URL.revokeObjectURL(u));urls=[null,null];$('fields').innerHTML='';[0,1].forEach(i=>{let l=document.createElement('label');l.className='drop';l.innerHTML='<b>View '+(i+1)+' &nbsp; / &nbsp; Drop or choose</b><img hidden alt="Preview"><input type="file" accept="image/png,image/jpeg">';let input=l.querySelector('input'),img=l.querySelector('img');function set(f){if(pending)return;files[i]=null;img.hidden=true;$('notice').textContent='';if(urls[i])URL.revokeObjectURL(urls[i]);if(!f)return;if(!f.size||!['image/jpeg','image/png'].includes(f.type)||f.size>20*1024*1024){input.value='';$('notice').textContent='Choose a JPEG or PNG up to 20 MiB.';return}files[i]=f;urls[i]=URL.createObjectURL(f);img.src=urls[i];img.hidden=false}input.onchange=()=>set(input.files[0]);l.ondragover=e=>e.preventDefault();l.ondrop=e=>{e.preventDefault();if(!pending){input.value='';set(e.dataTransfer.files[0])}};$('fields').append(l)})}
inputs();$('clear').onclick=()=>{inputs();$('notice').textContent=''};
function render(r){
 const [a,b]=r.grades,g=Math.max(a,b),gap=Math.abs(a-b),ref=r.ref;
 const diff=Math.abs(g-ref);
 $('result').innerHTML=`<div class="row top"><div><div class="micro">${ref===null?'Uploaded pair':'Validation example'} / G_max</div><h2>Two-view comparison</h2></div><div class="row"><button id="reset">New pair</button><button id="save">JSON ↓</button><button class="primary" id="pdf">Download PDF ↓</button></div></div>
 <div class="desk"><aside class="panel summary"><div><div class="label">Combined grade</div><div class="grade"><i>${g}</i> / ${labels[g]}</div></div>
 <div class="steps">${labels.map((t,i)=>'<div class="'+(i===g?'chosen':'')+'"><b>'+i+'</b>'+t+'</div>').join('')}</div>
 <div class="refs row"><div><div class="label">View gap</div><strong>${gap}</strong></div><div><div class="label">Reference</div><strong>${ref??'N/A'}</strong></div></div>
 <p class="${gap?'warning':''}">${gap?'Views differ by '+gap+' grade'+(gap===1?'':'s')+'.':'Both views agree.'} ${ref===null?'':g===ref?'Matches the reference.':'The result is '+diff+' grade'+(diff===1?'':'s')+(g<ref?' below':' above')+' the reference.'}</p>
 <p class="sub" style="margin-top:10px">G_max keeps the higher grade. Agreement cannot guarantee accuracy.</p></aside>
 <section id="viewer" class="panel">
 <div class="row toolbar"><div class="control"><select id="mode" aria-label="Image display"><option>Wipe</option><option>Overlay</option><option>Original</option></select>
 <label id="adjust"><span id="caption">Split</span><input id="range" aria-label="Split position or overlay strength" type="range" min="0" max="100" value="50"><output id="value">50%</output></label></div>
 <div class="control tools"><button id="zoom" aria-pressed="false">Magnifier 2×</button><button id="full">⛶ Fullscreen</button></div></div>
 <div class="pair">${r.images.map((v,i)=>`<div><div class="row"><b>View 0${i+1}</b><i>${r.grades[i]} / ${labels[r.grades[i]]}</i></div>
 <div class="stage" tabindex="0" aria-label="View ${i+1}. Use arrow keys to move the divider or magnifier.">
 <img alt="Processed view ${i+1}" draggable="false" src="${v[0]}">
 ${v[1]?'<div class="mask base"><img alt="Predicted grade activation" src="'+v[1]+'"></div><div class="marker"></div>':''}
 <div class="lens" hidden><img alt="" src="${v[0]}">${v[1]?'<div class="mask"><img alt="" src="'+v[1]+'"></div>':''}</div></div>
 <div class="sub">${v[1]?'':'No positive activation for this view.'}</div></div>`).join('')}</div>
 <div class="sub" id="hint"></div><div class="sub">Each Grad-CAM map uses its own scale. Brightness cannot establish lesion location or confidence.</div></section></div>`;
 const viewer=$('viewer'),range=$('range'),stages=[...viewer.querySelectorAll('.stage')];
 let lens=false,split=50,strength=100;
 function place(s,x,y){
   s.point=[x,y];
   const l=s.querySelector('.lens'),w=s.clientWidth,h=s.clientHeight;
   if(!lens||!w){l.hidden=true;return}
   l.hidden=false;
   const left=(w-l.offsetWidth)*x,top=(h-l.offsetHeight)*y;
   l.style.left=left+'px';l.style.top=top+'px';
   const offset=(l.clientWidth-2*w)*x;
   l.querySelectorAll('img').forEach(im=>{
     im.style.width=2*w+'px';im.style.left=offset+'px';im.style.top=(l.clientHeight-2*h)*y+'px'
   });
   const mask=l.querySelector('.mask');
   if(mask)mask.style.clipPath=$('mode').value==='Wipe'?'inset(0 0 0 '+Math.max(0,offset+2*w*split/100)+'px)':'none'
 }
 function draw(){
   const mode=$('mode').value, wipe=mode==='Wipe';
   $('adjust').hidden=mode==='Original';$('caption').textContent=wipe?'Split':'Strength';
   range.value=wipe?split:strength;$('value').textContent=range.value+'%';
   viewer.dataset.tool=lens?'lens':'normal';
   $('zoom').setAttribute('aria-pressed',String(lens));
   $('hint').textContent=lens?'Move across a view to magnify it. Use the slider to adjust the comparison.':wipe?'Drag either divider to compare both views. Left shows the input, right shows Grad-CAM.':mode==='Overlay'?'Adjust the strength of both predicted-grade overlays.':'Showing the processed model inputs.';
   stages.forEach(s=>{
     s.style.cursor=lens?'crosshair':wipe?'ew-resize':'default';
     const marker=s.querySelector('.marker');
     if(marker){marker.hidden=!wipe||lens;marker.style.left=split+'%';s.querySelector('.base').style.clipPath=wipe?'inset(0 0 0 '+split+'%)':'none'}
     s.querySelectorAll('.mask').forEach(el=>el.style.opacity=mode==='Original'?0:wipe?1:strength/100);
     place(s,...(s.point||[.5,.5]))
   })
 }
 range.oninput=()=>{if($('mode').value==='Wipe')split=+range.value;else strength=+range.value;draw()};
 $('mode').onchange=draw;$('zoom').onclick=()=>{lens=!lens;draw()};
 const clamp=x=>Math.max(0,Math.min(1,x));
 stages.forEach(s=>{
   function move(e){
     const rect=s.getBoundingClientRect(),x=clamp((e.clientX-rect.left)/rect.width),y=clamp((e.clientY-rect.top)/rect.height);
     if(lens)place(s,x,y);
     else if(s.hasPointerCapture(e.pointerId)&&$('mode').value==='Wipe'){split=Math.round(x*100);draw()}
   }
   s.onpointerdown=e=>{s.setPointerCapture(e.pointerId);move(e)};
   s.onpointermove=move;
   s.onkeydown=e=>{
    if(!e.key.startsWith('Arrow'))return;
    e.preventDefault();
    const dx=Number(e.key==='ArrowRight')-Number(e.key==='ArrowLeft'),dy=Number(e.key==='ArrowDown')-Number(e.key==='ArrowUp');
    if(lens)place(s,clamp(s.point[0]+dx*.05),clamp(s.point[1]+dy*.05));
    else if($('mode').value!=='Original'){range.value=+range.value+5*(dx-dy);range.oninput()}
   }
 });
 const sync=()=>{$('full').textContent=(document.fullscreenElement||viewer.classList.contains('full'))?'Exit fullscreen':'⛶ Fullscreen';draw()};
 document.onfullscreenchange=sync;
 $('full').onclick=async()=>{
    if(document.fullscreenElement)await document.exitFullscreen();
    else if(viewer.classList.contains('full'))viewer.classList.remove('full');
    else try{await viewer.requestFullscreen()}catch{viewer.classList.add('full')}
    sync()
 };
 document.onkeydown=e=>{if(e.key==='Escape'){viewer.classList.remove('full');sync()}};
 window.onresize=draw;draw();
 $('pdf').onclick=()=>{const link=document.createElement('a');link.download='RetinQ-research.pdf';link.href='data:application/pdf;base64,'+r.pdf;link.click()};
 $('reset').onclick=()=>{current=null;window.onresize=document.onkeydown=document.onfullscreenchange=null;$('result').innerHTML='';inputs();$('upload').hidden=true;show(false)};
$('save').onclick=()=>{let link=document.createElement('a');link.download='RetinQ-summary.json';link.href=URL.createObjectURL(new Blob([JSON.stringify({project:'RetinQ',purpose:'Research only',model:'ResNet18 G_max 384px',source:ref===null?'upload':'validation',views:r.grades,combined:g,reference:ref,gap},null,2)],{type:'application/json'}));link.click();setTimeout(()=>URL.revokeObjectURL(link.href),3000)}
}
async function run(demo){
if(pending)return;
if(!demo&&files.includes(null)){$('notice').textContent='Choose both images first.';return}
pending=true;$('notice').textContent='';$('busy').hidden=false;$('busy').scrollIntoView({block:'nearest'});document.querySelectorAll('#home button,#home input').forEach(x=>x.disabled=true);
try{let resp=await fetch('/predict',{method:'POST',headers:{'X-RetinQ':'local','X-First':demo?'0':String(files[0].size)},body:demo?'':new Blob(files)});let r=await resp.json();if(!resp.ok)throw Error(r.error);render(r);current=r;show(false)}
catch(e){$('notice').textContent=e.message;$('notice').scrollIntoView({block:'nearest'})}
finally{pending=false;$('busy').hidden=true;document.querySelectorAll('#home button,#home input').forEach(x=>x.disabled=false)}}
$('demo').onclick=()=>run(true);$('compare').onclick=()=>run(false);
</script></html>
'''
if __name__=="__main__":
    with ThreadingHTTPServer((HOST,PORT),Handler) as server:
        url=f"http://{HOST}:{PORT}/"
        print("RetinQ V2  | ",url," | Ctrl+C to stop",flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
