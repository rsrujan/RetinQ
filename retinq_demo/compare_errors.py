"""RetinQ E-H validation audit. Run python -m retinq_demo.compare_errors."""
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

RUNS = dict(E='resnet18-aug', F='resnet18-focal', G='resnet18-384', H='resnet18-ordinal')
P = [f'p{i}' for i in range(5)]


def load(models):
    rows, predictions, scores = None, {}, {}
    for name, folder in RUNS.items():
        path = models / folder / 'validation_predictions.csv'
        df = pd.read_csv(path, dtype={'image_id': str, 'patient_id': str})
        if len(df) != 400 or df.image_id.nunique() != 400 or df.patient_id.isna().any():
            raise ValueError(f'{name}: expected 400 unique images with patient IDs')
        df = df.set_index('image_id').sort_index()
        if not df.groupby('patient_id').size().eq(4).all():
            raise ValueError(f'{name}: expected four views per patient')
        if df.grade.value_counts().to_dict() != dict(enumerate([174,46,92,68,20])):
            raise ValueError(f'{name}: unexpected grade counts')
        keys = df[['patient_id','grade']]
        if rows is None:
            rows = keys.copy()
        elif not rows.equals(keys):
            raise ValueError(f'{name}: image IDs, patient IDs or labels differ from E')
        if not df.prediction.isin(range(5)).all():
            raise ValueError(f'{name}: invalid predicted grades')
        pred = df.prediction.to_numpy(dtype=int)
        p = df[P].to_numpy(dtype=float)
        if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(1),1,atol=1e-5):
            raise ValueError(f'{name}: invalid class probabilities')
        if name == 'H':
            # H counts thresholds. Its selected grade need not have maximum probability.
            q = df[[f'gt{i}' for i in range(4)]].to_numpy(dtype=float)
            if not np.allclose(q, 1-p.cumsum(1)[:,:4], atol=1e-5):
                raise ValueError('H: inconsistent cumulative scores')
            if ((pred < (q > .500001).sum(1)) | (pred > (q >= .499999).sum(1))).any():
                raise ValueError('H: prediction conflicts with ordinal thresholds')
        elif not np.allclose(p[np.arange(len(p)),pred], p.max(1), atol=1e-6):
            raise ValueError(f'{name}: prediction conflicts with class scores')
        predictions[name], scores[name] = pred, p
    return rows, predictions, scores


def analyze(models):
    rows, preds, probs = load(models)
    y = rows.grade.to_numpy(dtype=int)
    names = list(RUNS)
    correct = np.column_stack([preds[k] == y for k in names])
    rows['all_wrong'] = ~correct.any(1)
    rows['all_correct'] = correct.all(1)
    rows['same_wrong_grade'] = rows.all_wrong & np.all(
        np.column_stack(list(preds.values())) == preds['E'][:,None], axis=1)
    # Fixed equal-weight probability pool. Exact ties select the lower grade.
    probs['Mean4'] = np.mean(list(probs.values()), axis=0)
    preds['Mean4'] = probs['Mean4'].argmax(1)
    summary, pairs = {}, []
    for k, pred in preds.items():
        err = np.abs(pred-y)
        score = probs[k][np.arange(len(y)),pred]
        rows[k] = pred
        rows[k+'_score'] = score
        rows[k+'_wrong'] = err > 0
        rows[k+'_large'] = err >= 2
        rows[k+'_high_wrong'] = (score >= .90) & (err > 0)
        summary[k] = dict(correct=int((err==0).sum()), accuracy=(err==0).mean(),
                          macro_f1=f1_score(y,pred,average='macro'),
                          QWK=cohen_kappa_score(y,pred,weights='quadratic'),
                          MAE=err.mean(), large=int((err>=2).sum()),
                          g4_hits=int(((y==4)&(pred==4)).sum()),
                          high_wrong=int(rows[k+'_high_wrong'].sum()))
        for other, second in preds.items():
            if k != other:
                pairs.append(dict(baseline=k, alternative=other,
                                  fixed=int(((err>0)&(second==y)).sum()),
                                  lost=int(((err==0)&(second!=y)).sum())))
    rows['H_fixes_E'] = rows.E_wrong & ~rows.H_wrong
    rows['E_fixes_H'] = rows.H_wrong & ~rows.E_wrong
    flags = ['all_wrong','all_correct','same_wrong_grade','H_fixes_E','E_fixes_H']
    flags += [c for c in rows if c.endswith(('_wrong','_large')) and c not in flags]
    patients = rows.groupby('patient_id')[flags].sum().sort_values('all_wrong',ascending=False)
    grades = rows.groupby('grade')[flags].sum()
    grades.insert(0,'views',rows.groupby('grade').size())
    results = pd.DataFrame(summary).T
    pairs = pd.DataFrame(pairs)
    root = models/'audit_EFGH'
    root.mkdir(exist_ok=True)
    out = Path(mkdtemp(dir=root, prefix='run_'))
    for key, table in dict(metrics=results, by_grade=grades, patients=patients,
                           images=rows, all_wrong=rows[rows.all_wrong],
                           h_fixes_e=rows[rows.H_fixes_E]).items():
        table.to_csv(out/(key+'.csv'))
    pairs.to_csv(out/'pairs.csv',index=False)
    print('Aligned 400 validation views from 100 patients. Mean4 = equal probability average.')
    print(results.round(4).to_string())
    print(pairs[pairs.baseline=='E'].to_string(index=False))
    print(grades.iloc[:,:6].to_string())
    print('All four wrong:', int(rows.all_wrong.sum()), '| Same wrong grade:', int(rows.same_wrong_grade.sum()))
    print('Patients by number of views missed by all four:')
    print(patients.all_wrong.value_counts().reindex(range(5),fill_value=0).to_string())
    print('Private reports:',out)
    return out


if __name__ == '__main__':
    analyze(Path(__file__).resolve().parents[1]/'models')
