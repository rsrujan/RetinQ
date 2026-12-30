"""Experiment I. Run python -m retinq_demo.multiview from the project root."""
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

from .compare_errors import load


def pair(rows):
    ids = rows.index.to_series().str.extract(r'^(\d+)_([lr])([12])$')
    if ids.isna().any().any():
        raise ValueError('Expected image IDs like 301_l1 and 301_l2')
    patients = pd.to_numeric(rows.patient_id, errors='raise')
    if not np.array_equal(ids[0].astype(int), patients):
        raise ValueError('Patient ID and image prefix differ')
    table = pd.DataFrame(dict(patient=patients, eye=ids[1], view=ids[2],
                              pos=np.arange(len(rows))))
    views = table.pivot(index=['patient','eye'], columns='view', values='pos')
    if views.shape != (200, 2) or views.isna().any().any() or patients.nunique() != 100:
        raise ValueError('Expected 100 patients with two complete eyes each')
    a, b = views['1'].to_numpy(int), views['2'].to_numpy(int)
    y = rows.grade.to_numpy(int)
    if not np.array_equal(y[a], y[b]):
        raise ValueError(f'Inconsistent labels for {int((y[a]!=y[b]).sum())} eye pairs')
    return a, b, y[a]


def run(models):
    rows, pred, prob = load(models)
    a, b, y = pair(rows)
    prob['Mean4'] = np.mean(list(prob.values()), axis=0)
    pred['Mean4'] = prob['Mean4'].argmax(1)
    detail = pd.DataFrame(dict(view1=rows.index[a], view2=rows.index[b], grade=y,
                               patient_id=rows.patient_id.to_numpy()[a]))
    summary, matrices = {}, {}
    for name, p in prob.items():
        one, two = pred[name][a], pred[name][b]
        avg = (p[a]+p[b])/2
        # H uses the ordinal median, preserving its threshold decoder.
        if name == 'H':
            fused = (avg.cumsum(1)[:,:4] < .5).sum(1)
        else:
            fused = avg.argmax(1)
        for mode, guess in [('v1',one), ('v2',two), ('avg',fused), ('max',np.maximum(one,two))]:
            key = f'{name}_{mode}'
            detail[key] = guess
            err = np.abs(y-guess)
            summary[key] = dict(correct=int((err==0).sum()), accuracy=float((err==0).mean()),
                macro_f1=f1_score(y,guess,average='macro'),
                QWK=cohen_kappa_score(y,guess,weights='quadratic'), MAE=err.mean(),
                large=int((err>=2).sum()), g4_hits=int(((y==4)&(guess==4)).sum()),
                g4_false=int(((y!=4)&(guess==4)).sum()))
            matrices[key] = confusion_matrix(y,guess,labels=range(5)).ravel()
    metrics = pd.DataFrame.from_dict(summary,orient='index')
    root = models/'audit_I'
    root.mkdir(exist_ok=True)
    out = Path(mkdtemp(dir=root,prefix='run_'))
    metrics.to_csv(out/'metrics.csv')
    detail.to_csv(out/'eyes.csv',index=False)
    pd.DataFrame(matrices,index=[f'true{i}_pred{j}' for i in range(5) for j in range(5)]).T.to_csv(out/'confusions.csv')
    print('400 views / 200 paired eyes / 100 patients')
    print('Eyes per grade:',np.bincount(y).tolist())
    print(metrics.round(4).to_string())
    print('E_avg compared with E_v1')
    print('Corrected:',int(((detail.E_v1!=y)&(detail.E_avg==y)).sum()),
          'Lost:',int(((detail.E_v1==y)&(detail.E_avg!=y)).sum()))
    print('Private reports:',out)
    return metrics


if __name__ == '__main__':
    run(Path(__file__).resolve().parents[1]/'models')
