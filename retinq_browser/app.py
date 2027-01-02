from retinq_browser.policy import CSP
"""Serve the validated static browser build alongside the existing example."""
import os
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from retinq_web.app import sample,homepage
from fastapi.responses import HTMLResponse, Response
from starlette.staticfiles import StaticFiles

root=Path(__file__).resolve().parent/'public'
if os.getenv('RETINQ_UPLOADS','0')!='0':
    raise RuntimeError('Server uploads must remain disabled.')
for name in ('index.html','g.onnx','ort.wasm.min.js','ort-wasm-simd-threaded.mjs','ort-wasm-simd-threaded.wasm'):
    if not (root/name).is_file():raise RuntimeError('Build and verify retinq_browser/public before enabling this app.')
app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
@app.middleware('http')
async def protect(request,call_next):
    if request.method not in ('GET','HEAD'):
        return Response(status_code=405)
    result=await call_next(request)
    result.headers.update({'Content-Security-Policy':CSP,
      'X-Content-Type-Options':'nosniff','Referrer-Policy':'no-referrer','Cache-Control':'no-cache'})
    return result
@app.get('/')
async def index():
    return FileResponse(root/'index.html',media_type='text/html')
@app.get('/recorded')
async def recorded():
    return HTMLResponse(homepage(False))
@app.get('/health')
async def health():
    return {'status':'ok','mode':'browser','model_loaded':False,'server_uploads':False}
app.get('/example.pdf')(sample)
app.mount('/device',StaticFiles(directory=root))
