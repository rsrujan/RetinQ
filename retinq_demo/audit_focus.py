"""Descriptive Grad-CAM check for RetinQ. Run python -m retinq_demo.audit_focus."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import binary_propagation
from .gradcam_grade4 import maps, RetinQ, tensor, AUDIT, CACHE

def border(rgb, threshold):
    dark = rgb.max(axis=2) <= threshold
    seed = np.zeros_like(dark)
    seed[[0,-1],:] = True
    seed[:,[0,-1]] = True
    return binary_propagation(seed & dark, mask=dark)

def measure(h, mask):
    # Back-project mask coverage onto the native Grad-CAM grid.
    height,width = mask.shape
    rows,cols = h.shape
    coverage = mask.reshape(rows,height//rows,cols,width//cols).mean(axis=(1,3))
    if h.sum() <= 0:
        raise ValueError('Empty map. Recheck the previous Grad-CAM audit.')
    return 100 * float((coverage*h).sum()/h.sum())

def main(out=None):
    torch.set_num_threads(4)
    df = pd.read_csv(AUDIT/'cpu_comparison.csv')
    idx = pd.read_csv(CACHE/'index.csv')
    def aligned(d):
        return d[['image_id','patient_id','grade']].sort_values('image_id').reset_index(drop=True)
    if (len(df)!=400 or df.image_id.nunique()!=400 or not df.split.eq('validation').all()
            or not aligned(df).equals(aligned(idx[idx.split=='validation']))):
        raise ValueError('Validation audit and cache do not match')
    g = df[df.grade==4].copy()
    g['miss'] = g.cpu.ne(4)
    counts = g.groupby('patient_id').miss.agg(['sum','size'])
    if len(g)!=20 or len(counts)!=10 or not counts['size'].eq(2).all():
        raise ValueError('Unexpected cohort')
    counts['mixed'] = (counts['sum']>0)&(counts['sum']<counts['size'])
    counts = counts.sort_values(['mixed','sum'],ascending=False)
    ck = torch.load(AUDIT.parent/'best.pt',map_location='cpu',weights_only=True)
    if (ck['arch'],ck['mode'],ck['epoch']) != ('resnet18','aug',11):
        raise ValueError('Expected epoch 11 ResNet18 aug')
    net = RetinQ('resnet18',pretrained=False)
    net.load_state_dict(ck['state'])
    net.eval()
    records = []
    for n,pid in enumerate(counts.index,1):
        for i,r in enumerate(g[g.patient_id==pid].sort_values('image_id').itertuples(),1):
            rgb = np.load(CACHE/(str(r.image_id)+'.npy'),allow_pickle=False)
            if rgb.shape!=(256,256,3) or rgb.dtype!=np.uint8:
                raise ValueError('Expected 256x256 uint8 RGB')
            pred,prob,heat = maps(net,tensor(rgb,False).unsqueeze(0))
            if pred != r.cpu:
                raise ValueError('Prediction changed since audit')
            for threshold in (0,10):
                mask = border(rgb,threshold)
                area = 100*mask.mean()
                p = measure(heat[pred],mask)
                t = measure(heat[4],mask)
                records.append(dict(case=f'P{n:02}',view=i,pred=pred,score4=prob[4],
                    cutoff=threshold,result='Miss' if r.miss else 'Correct',
                    area_pct=area,pred_pct=p,g4_pct=t,pred_gap_pp=p-area,g4_gap_pp=t-area))
    data = pd.DataFrame(records)
    print('Verified 20 views. Two border definitions per view.')
    print('Mean percentages and gaps in percentage points:')
    print(data.groupby(['cutoff','result']).agg(views=('case','size'),patients=('case','nunique'),
          area_pct=('area_pct','mean'),pred_pct=('pred_pct','mean'),g4_pct=('g4_pct','mean'),
          pred_gap_pp=('pred_gap_pp','mean'),g4_gap_pp=('g4_gap_pp','mean')).round(2).to_string())
    print('P01 paired views, cutoff 10:')
    print(data[(data.case=='P01') & (data.cutoff==10)].round(4).to_string(index=False))
    out = out or Path.home()/'RetinQ-private'/'focus_grade4.csv'
    out.parent.mkdir(exist_ok=True,parents=True)
    data.to_csv(out,index=False)
    print('Private CSV:',out)

if __name__ == '__main__':
    main()
