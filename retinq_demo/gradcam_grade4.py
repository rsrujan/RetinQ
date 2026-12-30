"""Run python -m retinq_demo.gradcam_grade4 after the validation audit."""
from pathlib import Path
import webbrowser
import numpy as np
import pandas as pd
import torch
from PIL import Image
from .model import RetinQ, tensor
from .review_grade4 import CACHE, AUDIT, picture

def maps(net, x):
    # Differentiate the class logit with respect to the last spatial features.
    with torch.no_grad():
        a = net.features(x)
    a = a.detach().requires_grad_(True)
    logits = net.head(a)
    pred = int(logits.argmax(1).item())
    heat = {}
    for k in sorted({pred, 4}):
        grad, = torch.autograd.grad(logits[0,k], a, retain_graph=(k != 4))
        weights = grad.mean((2,3), keepdim=True)
        h = (weights * a.detach()).sum(1).relu()[0]
        # Independent check for this model's global-average-pooling + linear head.
        expected = (net.head[-1].weight[k].detach()[:,None,None] * a.detach()[0]).sum(0).relu() / h.numel()
        torch.testing.assert_close(h, expected, rtol=1e-4, atol=1e-6)
        if not torch.isfinite(h).all():
            raise ValueError('Invalid Grad-CAM values')
        heat[k] = h.numpy()
    return pred, logits.detach().softmax(1)[0].numpy(), heat

def overlay(rgb, heat, peak):
    if heat.max() <= 0:
        return '<p>No positive activation</p>'
    strength = np.asarray(Image.fromarray(heat / peak).resize((256,256), Image.Resampling.BILINEAR))
    alpha = strength[...,None]*0.8
    return picture(Image.fromarray((rgb*(1-alpha)+np.array([255,185,18])*alpha).clip(0,255).astype('uint8')),256)

def main(out=None, launch=True):
    torch.set_num_threads(4)
    run = AUDIT.parent
    df = pd.read_csv(AUDIT/'cpu_comparison.csv')
    idx = pd.read_csv(CACHE/'index.csv')
    keys = ['image_id','patient_id','grade']
    def aligned(d):
        return d[keys].sort_values('image_id').reset_index(drop=True)
    if (len(df)!=400 or df.image_id.nunique()!=400 or not df.split.eq('validation').all()
            or not aligned(df).equals(aligned(idx[idx.split=='validation']))):
        raise ValueError('Validation audit and index differ')
    g = df[df.grade==4].copy()
    g['miss'] = g.cpu.ne(4)
    counts = g.groupby('patient_id').miss.agg(['sum','size'])
    if len(g)!=20 or len(counts)!=10 or not counts['size'].eq(2).all():
        raise ValueError('Unexpected Grade 4 cohort')
    counts['mixed'] = (counts['sum']>0)&(counts['sum']<counts['size'])
    counts = counts.sort_values(['mixed','sum'], ascending=False)
    ck = torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    if (ck['arch'],ck['mode'],ck['epoch']) != ('resnet18','aug',11):
        raise ValueError('Expected the verified epoch 11 checkpoint')
    net = RetinQ('resnet18',pretrained=False)
    net.load_state_dict(ck['state'])
    net.eval()
    html = ['''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>RetinQ | Grad-CAM</title><style>
body{background:#101922;color:#edf6ff;font:16px/1.5 system-ui;max-width:900px;margin:3% auto;padding:0 3%}
section{display:flex;gap:12px;flex-wrap:wrap}article{background:#1b2b38;border-radius:12px;padding:14px;margin:12px 0}
h2{color:#82decd}img{display:block;margin-top:6px;max-width:100%}small{color:#ffca55}
</style><small>RETINQ / PRIVATE VALIDATION REVIEW</small><h1>Grade 4 · Grad-CAM</h1>
Gold shows positive contributions to a class score. Maps share a scale within each view only.
The coarse maps are enlarged to 256 pixels. They cannot identify lesions or establish why a prediction failed.
Correct predictions have one map because both targets are grade 4.''']
    empty = 0
    for n,pid in enumerate(counts.index,1):
        html.append(f'<h2>P{n:02}</h2>')
        for i,r in enumerate(g[g.patient_id==pid].sort_values('image_id').itertuples(),1):
            rgb = np.load(CACHE/(str(r.image_id)+'.npy'), allow_pickle=False)
            pred,prob,heat = maps(net,tensor(rgb,False).unsqueeze(0))
            if pred != r.cpu:
                raise ValueError(f'Prediction differs from audit at P{n:02} view {i}')
            peak = max(h.max() for h in heat.values())
            empty += sum(h.max()<=0 for h in heat.values())
            status = 'Correct' if pred==4 else 'Miss'
            html.append(f'<article><b>View {i} · {status} · predicted {pred}</b><section><div>Input'+picture(Image.fromarray(rgb),256)+'</div>')
            for k,h in heat.items():
                html.append(f'<div>Grade {k} · score {prob[k]:.1%}'+overlay(rgb,h,peak)+'</div>')
            html.append('</section></article>')
    out = out or Path.home()/'RetinQ-private'/'gradcam_grade4.html'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text('\n'.join(html), encoding='utf-8')
    print('Predictions matching audit: 20 / 20')
    print('Maps checked:',20+int(g.miss.sum()),'| No positive activation:',empty)
    print('Private report:',out)
    if launch:
        webbrowser.open(out.as_uri())

if __name__=='__main__':
    main()
