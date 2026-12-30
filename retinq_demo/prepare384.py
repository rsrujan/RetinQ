"""Run from D:/RetinQ with python -m retinq_demo.prepare384."""
from pathlib import Path
import argparse
import tempfile
import zipfile
import shutil
import numpy as np
import pandas as pd
import cv2
from .prepare import CACHE, records, read, crop_rgb, fit

CODE = ['retinq_demo/'+s+'.py' for s in ('__init__','model','train','prepare')] + ['src/data/retina_crop.py']

def resize384(crop):
    h,w = crop.shape[:2]
    scale = 384/max(h,w)
    x,y = max(1,round(w*scale)), max(1,round(h*scale))
    a = np.zeros((384,384,3),np.uint8)
    top,left = (384-y)//2,(384-x)//2
    a[top:top+y,left:left+x] = cv2.resize(crop,(x,y),interpolation=cv2.INTER_AREA)
    return a

def main(pilot=False):
    parent = CACHE.parent
    final = parent/'retinq384'
    output = parent/'RetinQ-G-input.zip'
    if not pilot and (output.exists() or final.exists()):
        raise FileExistsError('Existing G output found. No files changed.')
    baseline = pd.read_csv(CACHE/'index.csv')
    items = list(records())
    keys = ['split','image_id','patient_id','grade']
    actual = pd.DataFrame([(s,r.image_id,r.patient_id,int(r.dr_grade)) for s,r,_ in items],columns=keys)
    pd.testing.assert_frame_equal(actual,baseline[keys],check_dtype=False)
    if not actual.image_id.str.fullmatch(r'[0-9]+_[lr][0-9]+').all():
        raise ValueError('Unexpected image IDs')
    for part, counts in [('training',[530,138,230,214,72]),('validation',[174,46,92,68,20])]:
        if actual[actual.split==part].grade.value_counts().sort_index().to_dict()!=dict(enumerate(counts)):
            raise ValueError('Unexpected split counts')
    print('Matched 1184 training and 400 validation rows in baseline order.')
    if not pilot and shutil.disk_usage(parent).free < 2*1024**3:
        raise OSError('Allow 2 GiB for temporary cache and ZIP.')
    if pilot:
        items=[next(t for t in items if t[0]=='training' and t[1].dr_grade==g) for g in range(5)]
    with tempfile.TemporaryDirectory(dir=parent,prefix='g-build-') as tmp:
        stage = Path(tmp)
        cache = stage/'retinq384'
        cache.mkdir()
        for i,(_,r,path) in enumerate(items,1):
            rgb = read(path)
            crop,_ = crop_rgb(rgb)
            name = r.image_id+'.npy'
            if not np.array_equal(fit(crop),np.load(CACHE/name,allow_pickle=False)):
                raise ValueError(f'Baseline pixels differ at row {i}. Check original data and crop code.')
            new = resize384(crop)
            if not new.any(): raise ValueError(f'Empty output at row {i}')
            if pilot:
                print('Grade',r.dr_grade,'original',rgb.shape,'crop',crop.shape,'output',new.shape)
            else:
                np.save(cache/name,new,allow_pickle=False)
                if i%100==0: print('Verified and resized',i,flush=True)
        if pilot:
            print('Pilot passed. No cache or ZIP written.')
            return
        shutil.copyfile(CACHE/'index.csv',cache/'index.csv')
        bundle = stage/output.name
        print('Packaging 1584 images...',flush=True)
        with zipfile.ZipFile(parent/'RetinQ-E-input.zip') as old, zipfile.ZipFile(bundle,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            lookup={n.replace(chr(92),'/'):n for n in old.namelist()}
            index=pd.read_csv(old.open(lookup['data/processed/retinq256/index.csv']))
            pd.testing.assert_frame_equal(index[keys],baseline[keys],check_dtype=False)
            for name in CODE:
                z.writestr(name,old.read(lookup[name]))
            for path in sorted(cache.iterdir()):
                z.write(path,'data/processed/retinq384/'+path.name)
            z.comment=b'DeepDRiD v1.1, deepdrdoc, doi:10.5281/zenodo.8248825. Filtered, cropped, resized. https://creativecommons.org/licenses/by-sa/4.0/'
        with zipfile.ZipFile(bundle) as z:
            if z.testzip() is not None: raise ValueError('ZIP integrity failure')
        cache.rename(final)
        bundle.rename(output)
        print('Verified 1584 baseline pixel matches. Saved',output,round(output.stat().st_size/2**20,1),'MiB')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pilot',action='store_true')
    main(parser.parse_args().pilot)
