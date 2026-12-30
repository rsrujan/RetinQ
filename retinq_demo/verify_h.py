"""Run python -m retinq_demo.verify_h from the RetinQ root."""
import json
import numpy as np
import pandas as pd
from .train_ordinal import evaluate, splits


def audit(va, saved, metrics, history, logits):
    keys = ['image_id', 'patient_id', 'grade']
    pd.testing.assert_frame_equal(va[keys].reset_index(drop=True), saved[keys], check_dtype=False)
    ref = saved.prediction.to_numpy()
    q = saved[[f'gt{i}' for i in range(4)]].to_numpy()
    if q.shape != (400, 4) or not np.isfinite(q).all() or (q < 0).any() or (q > 1).any() or (np.diff(q, axis=1)>0).any():
        raise ValueError('Invalid saved threshold probabilities')
    if logits.shape != q.shape or not np.isfinite(logits).all() or (np.diff(logits, axis=1)>0).any():
        raise ValueError('Invalid CPU logits')
    pred = (logits > 0).sum(1)
    cpu = 1 / (1 + np.exp(-logits.astype(float)))
    delta = np.abs(cpu-q).max(axis=1)
    stats, report = evaluate(va.grade.to_numpy(), pred)
    print('Matching predictions:', int((ref == pred).sum()), '/ 400')
    print('Maximum threshold probability difference:', delta.max())
    print(pd.DataFrame({'CPU':stats,'Colab':{k:metrics[k] for k in stats}}))
    print(np.array(report['confusion_true_by_predicted']))
    row = history.loc[history.epoch == metrics['epoch']].iloc[0]
    if not np.array_equal(pred, ref) or report['confusion_true_by_predicted'] != metrics['confusion_true_by_predicted']:
        raise ValueError('CPU predictions differ from saved results')
    for k, v in stats.items():
        np.testing.assert_allclose([metrics[k], row[k]], v, atol=1e-6)
    np.testing.assert_allclose(cpu, q, atol=1e-4, rtol=0)
    return va[keys].assign(cpu=pred, colab=ref, max_threshold_difference=delta)


def main():
    import torch
    from .train import ROOT, CACHE, Eyes
    from .ordinal_model import OrdinalRetinQ
    torch.set_num_threads(4)
    run = ROOT/'models'/'resnet18-ordinal'
    _, va = splits(pd.read_csv(CACHE/'index.csv'))
    saved = pd.read_csv(run/'validation_predictions.csv')
    history = pd.read_csv(run/'history.csv')
    metrics = json.loads((run/'metrics.json').read_text())
    ck = torch.load(run/'best.pt', map_location='cpu', weights_only=True)
    if history.epoch.tolist() != list(range(1,12)) or history.loc[history.macro_f1.idxmax(),'epoch'] != 7:
        raise ValueError('Expected 11 epochs and best macro F1 at epoch 7')
    if (ck['arch'],ck['mode'],ck['epoch'],metrics['epoch']) != ('resnet18','ordinal',7,7) or not np.isclose(ck['score'],metrics['macro_f1']):
        raise ValueError('Unexpected Experiment H checkpoint')
    net = OrdinalRetinQ(pretrained=False)
    net.load_state_dict(ck['state'])
    net.eval()
    loader = torch.utils.data.DataLoader(Eyes(va,False,False),batch_size=8,shuffle=False)
    chunks = []
    with torch.inference_mode():
        for i,(x,_) in enumerate(loader,1):
            if tuple(x.shape[1:]) != (3,256,256):
                raise ValueError('Expected 256 pixel cache')
            chunks.append(net(x).numpy())
            if i%5 == 0:
                print('CPU validation', i, '/', len(loader), flush=True)
    result = audit(va,saved,metrics,history,np.concatenate(chunks))
    (run/'audit').mkdir(exist_ok=True)
    result.to_csv(run/'audit'/'cpu_comparison.csv',index=False)
    print('PASS - Experiment H labels and metrics reproduced on CPU.')


if __name__ == '__main__':
    main()
