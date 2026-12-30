"""Run from the repository root. Only training images enter the visual pilot."""
from pathlib import Path
import argparse
from collections import defaultdict, Counter
import cv2
import numpy as np
from src.data.retina_crop import crop_rgb

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data/processed/retinq256'
SPLITS = ROOT / 'data/splits'


def fit(rgb, method=cv2.INTER_AREA):
    h, w = rgb.shape[:2]
    scale = 256 / max(h, w)
    x, y = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(rgb, (x, y), interpolation=method)
    result = np.zeros((256, 256, 3), np.uint8)
    top, left = (256-y)//2, (256-x)//2
    result[top:top+y, left:left+x] = small
    return result


def enhance(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(2., (8, 8)).apply(lab[:, :, 0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    enhanced[np.all(rgb == 0, axis=2)] = 0
    return enhanced


def preprocess(rgb):
    crop, decision = crop_rgb(rgb)
    return fit(crop), decision


def records():
    import pandas as pd
    seen, patients = set(), set()
    for part, csv, n, p in [('training','train_filtered',1184,296),('validation','validation',400,100)]:
        df = pd.read_csv(SPLITS / (csv+'.csv'))
        if (len(df)!=n or df.patient_id.nunique()!=p or df.image_id.nunique()!=n
                or df.patient_id.isna().any() or not df.dr_grade.isin(range(5)).all()
                or seen.intersection(df.image_id) or patients.intersection(df.patient_id)
                or not df.groupby('patient_id').size().eq(4).all()):
            raise ValueError('Split validation failed for '+part)
        seen.update(df.image_id)
        patients.update(df.patient_id)
        index = defaultdict(set)
        for folder in (ROOT/'data/raw/DeepDRiD').rglob('regular-fundus-'+part):
            for file in folder.rglob('*.jpg'):
                index[file.stem].add(file)
        for row in df.itertuples():
            if len(index[row.image_id]) != 1:
                raise ValueError('Missing or ambiguous file '+row.image_id)
            yield part, row, next(iter(index[row.image_id]))


def preview(rgb):
    import matplotlib.pyplot as plt
    crop, decision = crop_rgb(rgb)
    methods = [('Nearest',0),('Linear',1),('Cubic',2),('Area',3),('Lanczos',4)]
    fig, axes = plt.subplots(3, 5, figsize=(16,10), layout='constrained')
    def show(ax, title, img):
        ax.imshow(img, interpolation='nearest')
        ax.set_title(title)
        ax.axis('off')
    for i,(name, method) in enumerate(methods):
        small = fit(crop, method)
        show(axes[0,i], name, small)
        show(axes[1,i], 'Center detail', small[96:160,96:160])
    base = fit(crop)
    for ax,(name,img) in zip(axes[2], [('Original',rgb),('Crop',crop),
            ('Direct square',cv2.resize(crop,(256,256),interpolation=cv2.INTER_AREA)),
            ('Padded',base),('Padded + CLAHE',enhance(base))]):
        show(ax,name,img)
    fig.suptitle('RetinQ   /   Training sample   •   256 px', fontsize=19)
    out = ROOT/'data/processed/previews/resize_pilot.png'
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=140)
    print(rgb.shape, decision.reason, crop.shape, base.shape, out)
    plt.close(fig)


def run(pilot=False):
    import pandas as pd
    if pilot:
        preview(read(next(records())[2]))
        return
    CACHE.mkdir(parents=True,exist_ok=True)
    manifest = CACHE/'index.csv'
    manifest.unlink(missing_ok=True)
    rows = []
    for part, row, path in records():
        image, decision = preprocess(read(path))
        np.save(CACHE/(row.image_id+'.npy'),image,allow_pickle=False)
        rows.append((part,row.image_id,row.patient_id,int(row.dr_grade),decision.reason))
        if len(rows)%100==0:
            print('Processed',len(rows),flush=True)
    table = pd.DataFrame(rows,columns=['split','image_id','patient_id','grade','reason'])
    print(pd.crosstab(table.split,table.reason))
    table.to_csv(manifest,index=False)
    print('Saved',len(rows),manifest)


def read(path):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError('Unreadable '+str(path))
    return cv2.cvtColor(img,cv2.COLOR_BGR2RGB)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot',action='store_true')
    run(parser.parse_args().pilot)
