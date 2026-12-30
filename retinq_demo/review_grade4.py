"""Run python -m retinq_demo.review_grade4 from the RetinQ root. Local only."""
from pathlib import Path
import base64
import io
import webbrowser
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data/processed/retinq256'
AUDIT = ROOT / 'models/resnet18-aug/audit'

def picture(im, width):
    im.thumbnail((width, width), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format='PNG')
    return '<img alt="Retinal view" src="data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode() + '">'

def main(out=None, launch=True):
    df = pd.read_csv(AUDIT/'cpu_comparison.csv')
    index = pd.read_csv(CACHE/'index.csv')
    fields = ['image_id','patient_id','grade']
    def aligned(d):
        return d[fields].sort_values('image_id').reset_index(drop=True)
    if (len(df)!=400 or df.image_id.nunique()!=400 or not df.split.eq('validation').all()
        or not df.cpu.isin(range(5)).all() or df.patient_id.isna().any()
        or not aligned(df).equals(aligned(index[index.split=='validation']))):
        raise ValueError('Audit and validation index do not match. Check the selected run.')
    g = df[df.grade==4].copy()
    g['miss'] = g.cpu.ne(4)
    if len(g)!=20 or g.patient_id.nunique()!=10:
        raise ValueError('Expected 20 grade 4 views from 10 patients.')
    raw = {}
    for folder in (ROOT/'data/raw/DeepDRiD').rglob('regular-fundus-validation'):
        for path in folder.rglob('*.jpg'):
            raw.setdefault(path.stem, []).append(path)
    html = ['''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>RetinQ | Grade 4 review</title><style>
body{background:#101922;color:#eef5fc;font:16px/1.5 system-ui;max-width:1100px;margin:3% auto;padding:0 3%}
article{background:#1c2b39;border-radius:12px;padding:16px;margin:12px 0}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,310px),1fr));gap:12px}
img{max-width:100%;max-height:380px;display:block;margin:auto}summary{cursor:pointer;color:#acd5ff}
b{color:#ffba88}strong{color:#62dbc0}small{color:#acc0d5}details img{max-height:none}
</style><small>RETINQ &nbsp; / &nbsp; PRIVATE VALIDATION REVIEW</small>
<h1>True grade 4</h1>''']
    html.append(f'{len(g)} views across {g.patient_id.nunique()} patients · {g.miss.sum()} misses. '
                'Only grade 4 views appear here. Patient labels are local aliases. '
                'Compare framing, sharpness and brightness. Expand a full frame to check cropping.')
    counts = g.groupby('patient_id').miss.agg(['sum','size'])
    counts['mixed'] = (counts['sum']>0)&(counts['sum']<counts['size'])
    counts = counts.sort_values(['mixed','sum'], ascending=False)
    print('Grade 4 views and misses per patient:')
    print(counts.groupby(['size','sum']).size().rename_axis(['views','misses']).rename('patients'))
    missing = 0
    for n,(pid,row) in enumerate(counts.iterrows(),1):
        html.append(f'<h2>P{n:02} · {row["sum"]} of {row["size"]} missed</h2><section>')
        for i,r in enumerate(g[g.patient_id==pid].sort_values('image_id').itertuples(),1):
            key = str(r.image_id)
            if Path(key).name!=key or '/' in key or chr(92) in key:
                raise ValueError('Invalid image key')
            a = np.load(CACHE/(key+'.npy'),allow_pickle=False)
            if a.shape!=(256,256,3) or a.dtype!=np.uint8:
                raise ValueError('Unexpected cached RGB format')
            badge = '<b>Miss</b>' if r.miss else '<strong>Correct</strong>'
            html.append(f'<article>View {i} · predicted {r.cpu} · {badge}<p>'+picture(Image.fromarray(a),256)+'</p>')
            if len(raw.get(key,[]))==1:
                with Image.open(raw[key][0]) as im:
                    html.append('<details><summary>Full frame preview</summary>'+picture(ImageOps.exif_transpose(im).convert('RGB'),1000)+'</details>')
            else:
                missing += 1
                html.append('<small>Full frame unavailable or ambiguous</small>')
            html.append('</article>')
        html.append('</section>')
    out = out or Path.home()/'RetinQ-private'/'grade4.html'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text('\n'.join(html),encoding='utf-8')
    print('Full frame previews:',len(g)-missing,'/',len(g))
    print('Private report:',out)
    if launch:
        webbrowser.open(out.as_uri())

if __name__ == '__main__':
    main()
