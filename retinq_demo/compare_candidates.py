"""Read-only paired analysis. Pass the Experiment I report directory."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

NAMES = ['E_v1', 'E_max', 'G_v1', 'G_max']


def read_report(folder):
    d = pd.read_csv(folder / 'eyes.csv').sort_values(['patient_id','view1'])
    if len(d) != 200 or not d.groupby('patient_id').size().eq(2).all() or d.patient_id.nunique() != 100:
        raise ValueError('Expected 100 patients with two eyes each')
    if d.grade.value_counts().to_dict() != dict(enumerate([87,23,46,34,10])):
        raise ValueError('Unexpected label counts')
    ids = d.view1.str.extract(r'^(\d+)_([lr])1$')
    if (ids.isna().any().any() or d.view1.nunique()!=200 or
            not np.array_equal(ids[0].astype(int), d.patient_id) or
            not np.array_equal(d.view1.str[:-1]+'2', d.view2)):
        raise ValueError('Invalid eye pairing')
    cm = pd.read_csv(folder / 'confusions.csv',index_col=0)
    cols = [f'true{i}_pred{j}' for i in range(5) for j in range(5)]
    for name in NAMES+['E_v2','G_v2']:
        if not d[name].isin(range(5)).all():
            raise ValueError('Invalid predictions in '+name)
        mat = np.bincount((5*d.grade+d[name]).to_numpy(int),minlength=25)
        if not np.array_equal(mat, cm.loc[name,cols]):
            raise ValueError('Confusion matrix mismatch for '+name)
    for k in ['E','G']:
        if not (d[k+'_max']==d[[k+'_v1',k+'_v2']].max(axis=1)).all():
            raise ValueError('Incorrect maximum for '+k)
    return d


def compare(folder):
    d = read_report(folder)
    y = d.grade.to_numpy(int)
    errors = {k:d[k].to_numpy(int)-y for k in NAMES}
    hits = pd.DataFrame({k:np.bincount(y[e==0],minlength=5) for k,e in errors.items()})
    hits.insert(0,'eyes',np.bincount(y))
    print('Correct eyes by true grade')
    print(hits.to_string())
    print('Grade 4 eyes by predicted grade (0 through 4)')
    for k,e in errors.items():
        print(k, np.bincount((y+e)[y==4],minlength=5).tolist())
    # Each row is one patient. Both eyes stay together in every resample.
    draws = np.random.default_rng(42).integers(100,size=(5000,100))
    for a,b in [('E_v1','G_max'),('G_v1','G_max'),('E_v1','E_max')]:
        x,z = abs(errors[a]),abs(errors[b])
        print(f'\n{b} minus {a} | exploratory 95% patient bootstrap intervals')
        print('Corrected',sum((x>0)&(z==0)), 'Lost',sum((x==0)&(z>0)))
        print('Large errors removed',sum((x>=2)&(z<2)), 'Introduced',sum((x<2)&(z>=2)))
        for label,delta in [('Accuracy (pp)',100*((z==0).astype(int)-(x==0))),
                            ('Large error rate (pp)',100*((z>=2).astype(int)-(x>=2))),
                            ('MAE',z-x)]:
            paired = delta.reshape(100,2).mean(axis=1)
            lo,hi = np.percentile(paired[draws].mean(axis=1), [2.5,97.5])
            print(f'{label}: {paired.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    compare(parser.parse_args().folder)
