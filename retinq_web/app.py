"""FastAPI adapter for RetinQ Lab V2. No access to validation records."""
import asyncio
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool
import retinq_lab_v2 as lab
from retinq_ui.preprocessing import validate

LIMIT = 20 * 1024 * 1024

def homepage(live):
    page = lab.PAGE.replace("Local research / V2", "Research / V2")
    page = page.replace("Run example", "View recorded example")
    page = page.replace("The validation example shows a known grading error.",
        "Recorded validation grades only. No patient photographs are included.")
    page = page.replace("Use two different, de-identified photographs",
        "Images are sent to this server for processing. Use only authorized, de-identified research photographs")
    if not live:
        page = page.replace('<button id="open">+ &nbsp; Upload pair</button>',
                            '<button id="open" disabled>Uploads off</button>')
    start = page.index("$('demo').onclick=()=>run(true)")
    end = page.index("</script>", start)
    page = page[:start] + """
$('demo').onclick=()=>{
  if(pending)return;
  $('notice').textContent='';
  current={recorded:true};
  $('result').innerHTML=`
    <div class="row"><h2>Recorded validation example</h2><button id="back">Back to lab</button></div>
    <div class="panel pad space">
    <div class="micro">Saved grades / No live inference</div>
    <h2>View 1 scored 3 and view 2 scored 0</h2>
    <p>G_max selected grade 3. The reference was grade 4. The two views differed by three grades, while the combined prediction missed by one.</p>
    <div class="scale">${labels.map((t,i)=>'<div class="'+(i===3?'active':'')+'"><b>'+i+'</b>'+t+'</div>').join('')}</div>
    <p>Patient images are excluded. The gap describes disagreement and cannot establish confidence.</p>
    <div class="actions"><a class="btn" href="/example.pdf" download>Download example PDF</a></div></div>`;
  $('back').onclick=()=>{current=null;$('result').innerHTML='';show(false)};
  show(false)
};
$('compare').onclick=()=>run(false);
""" + page[end:]
    return page

@asynccontextmanager
async def lifespan(app):
    live = os.getenv("RETINQ_UPLOADS","0") == "1"
    if live:
        await run_in_threadpool(lab.model)
    app.state.page = homepage(live)
    app.state.live = live
    app.state.busy = False
    yield

app = FastAPI(lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)

@app.middleware("http")
async def headers(request,call_next):
    response = await call_next(request)
    response.headers.update({"Cache-Control":"no-store","X-Content-Type-Options":"nosniff",
        "Content-Security-Policy":"default-src 'none'; img-src data: blob:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"})
    return response

@app.get("/")
async def home():
    return HTMLResponse(app.state.page)

@app.get("/health")
async def health():
    return {"status":"ok","mode":"inference" if app.state.live else "recorded","model_loaded":app.state.live}

@app.get("/example.pdf")
async def sample():
    import base64
    return Response(base64.b64decode(lab.report([3,0],4)),media_type="application/pdf")

def fail(status,message):
    return JSONResponse({"error":message},status_code=status)

@app.post("/predict")
async def predict(request:Request):
    if not app.state.live:
        return fail(503,"Live uploads are disabled.")
    if request.headers.get("x-retinq")!="local" or request.headers.get("sec-fetch-site","same-origin")!="same-origin":
        return fail(403,"Use the RetinQ page.")
    try:
        size = int(request.headers.get("content-length","-1"))
        cut = int(request.headers.get("x-first","-1"))
    except ValueError:
        return fail(400,"Invalid upload headers.")
    if size>2*LIMIT or max(cut,size-cut)>LIMIT:
        return fail(413,"Each image must be at most 20 MiB.")
    if not 0<cut<size:
        return fail(400,"Two images required.")
    if app.state.busy:
        return fail(429,"A comparison is running. Try again shortly.")
    app.state.busy=True
    try:
        data=bytearray()
        async with asyncio.timeout(45):
            async for chunk in request.stream():
                if len(data)+len(chunk)>size:
                    return fail(413,"Upload exceeds declared size.")
                data.extend(chunk)
        if len(data)!=size:
            return fail(400,"Incomplete upload.")
        def compute():
            pair=bytes(data)
            validate(pair[:cut])
            validate(pair[cut:])
            return lab.analyze(pair,cut)
        return await run_in_threadpool(compute)
    except TimeoutError:
        return fail(408,"Upload timed out.")
    except (ValueError,OSError):
        return fail(422,"Check both files. Choose distinct readable JPEG or PNG views.")
    except Exception:
        return fail(500,"Comparison unavailable.")
    finally:
        app.state.busy=False
