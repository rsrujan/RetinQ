"""Compare all completed runs. Check per-grade metrics before choosing a model."""
import json
import pandas as pd
from .prepare import ROOT

if __name__=='__main__':
    rows=[]
    for path in (ROOT/'models').glob('*/metrics.json'):
        record=json.loads(path.read_text())
        rows.append(dict(run=path.parent.name,**{k:record[k] for k in
                         ['epoch','accuracy','macro_f1','grade4_recall','qwk']}))
    if not rows:
        raise SystemExit('No completed runs yet.')
    table=pd.DataFrame(rows).sort_values('macro_f1',ascending=False)
    print(table.round(4).to_string(index=False))
    table.to_csv(ROOT/'models/comparison.csv',index=False)
