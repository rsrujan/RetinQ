import base64
from io import BytesIO
import os
from threading import Lock
import numpy as np
import cv2
from PIL import Image, ImageOps
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from .model import RetinQ, explain, tensor
from .prepare import ROOT, preprocess

torch.set_num_threads(2)
app = FastAPI(title='RetinQ',docs_url=None,redoc_url=None)
lock = Lock()
path = ROOT/os.environ.get('RETINQ_MODEL','models/cnn-aug/best.pt')
model = None
if path.is_file():
    data = torch.load(path,map_location='cpu',weights_only=True)
    model = RetinQ(data['arch'])
    model.load_state_dict(data.pop('state'))
    model.eval()


@app.get('/')
def page():
    return FileResponse(ROOT/'retinq_demo/index.html')


@app.get('/health')
def health():
    return {'ready':model is not None}


def predict(raw):
    with lock:
        try:
            with Image.open(BytesIO(raw),formats=['PNG','JPEG']) as im:
                if im.width*im.height>16000000 or min(im.size)<128 or getattr(im,'n_frames',1)!=1:
                    raise ValueError()
                rgb = np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
        except (OSError,ValueError,Image.DecompressionBombError,SyntaxError):
            raise HTTPException(422,'Use a single JPEG or PNG, at least 128 px per side and up to 16 MP.')
        img,decision = preprocess(rgb)
        if decision.reason=='review_no_contour' or img.std()<3:
            raise HTTPException(422,'Image too uniform or no usable contour.')
        probs,cam = explain(model,tensor(img,data['mode']=='clahe')[None])
        overlay = None
        if cam.max()>0:
            heat = cv2.applyColorMap((255*cv2.resize(cam,(256,256))).astype('uint8'),cv2.COLORMAP_INFERNO)
            mix = cv2.addWeighted(img[:,:,::-1].copy(),.62,heat,.38,0)
            overlay = base64.b64encode(cv2.imencode('.png',mix)[1]).decode()
        return dict(scores=probs,overlay=overlay,policy=decision.reason,arch=data['arch'],mode=data['mode'])


@app.post('/predict')
async def inference(request:Request):
    if model is None:
        raise HTTPException(503,'No trained checkpoint loaded.')
    raw = bytearray()
    async for part in request.stream():
        if len(raw)+len(part)>8*1024*1024:
            raise HTTPException(413,'8 MiB maximum.')
        raw.extend(part)
    return await run_in_threadpool(predict,raw)
