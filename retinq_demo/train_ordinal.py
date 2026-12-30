"""Experiment H. Run python -m retinq_demo.train_ordinal --smoke first."""
import argparse
import json
import random
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, cohen_kappa_score


def evaluate(y, pred):
    labels = list(range(5))
    report = classification_report(y, pred, labels=labels, output_dict=True, zero_division=0)
    distance = np.abs(y.astype(int) - pred.astype(int))
    summary = dict(accuracy=float(np.mean(y == pred)), macro_f1=report['macro avg']['f1-score'],
                   grade1_recall=report['1']['recall'], grade4_recall=report['4']['recall'],
                   qwk=float(cohen_kappa_score(y, pred, labels=labels, weights='quadratic')),
                   mae=float(distance.mean()), large_error_rate=float(np.mean(distance >= 2)),
                   grade4_to_0=int(np.sum((y == 4) & (pred == 0))))
    report['confusion_true_by_predicted'] = confusion_matrix(y, pred, labels=labels).tolist()
    return summary, report


def splits(df):
    tr, va = [df[df.split == s].reset_index(drop=True) for s in ('training', 'validation')]
    if len(df) != 1584 or df.image_id.nunique() != 1584 or df.patient_id.isna().any():
        raise ValueError('Invalid image or patient IDs')
    if not df.image_id.str.fullmatch(r'[0-9]+_[lr][0-9]+').all():
        raise ValueError('Invalid image filename')
    if set(tr.patient_id) & set(va.patient_id):
        raise ValueError('Patient overlap')
    for frame, counts in [(tr, [530,138,230,214,72]), (va, [174,46,92,68,20])]:
        if frame.grade.value_counts().to_dict() != dict(enumerate(counts)):
            raise ValueError('Grade counts differ from experiment E')
        if not frame.groupby('patient_id').size().eq(4).all():
            raise ValueError('Expected four views per patient')
    return tr, va


def main(smoke=False):
    import torch
    from torch.utils.data import DataLoader
    from .train import Eyes, CACHE, ROOT
    from .ordinal_model import OrdinalRetinQ, predict_grade
    from .ordinal_loss import ordinal_loss

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = 'cpu' if smoke or not torch.cuda.is_available() else 'cuda'
    tr, va = splits(pd.read_csv(CACHE / 'index.csv'))
    out = ROOT / 'models' / 'resnet18-ordinal'
    if not smoke and out.exists():
        raise FileExistsError(f'Preserving existing run in {out}')
    train = DataLoader(Eyes(tr, False, True), batch_size=4 if smoke else 16, shuffle=True)
    valid = DataLoader(Eyes(va, False, False), batch_size=16, shuffle=False)
    model = OrdinalRetinQ(pretrained=not smoke).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    print('Experiment H', device, len(tr), len(va), flush=True)
    if not smoke:
        out.mkdir(parents=True, exist_ok=False)
        config = dict(seed=42, resolution=256, batch=16, lr=1e-4, max_epochs=12, patience=4,
                      optimizer='AdamW', loss='equal threshold BCE summed per image',
                      selection='macro_f1', decoder='count logits > 0', pretrained=True,
                      torch=str(torch.__version__), device=device)
        (out / 'config.json').write_text(json.dumps(config, indent=2))
    best, stale, history = -1., 0, []
    for epoch in range(1, 13):
        model.train()
        losses = []
        for x, y in train:
            if tuple(x.shape[1:]) != (3, 256, 256):
                raise ValueError('Expected the 256 pixel cache')
            opt.zero_grad(set_to_none=True)
            loss = ordinal_loss(model(x.to(device)), y.to(device))
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward()
            opt.step()
            losses.append(loss.item())
            if smoke:
                model.eval()
                with torch.no_grad():
                    z = model(next(iter(valid))[0][:4])
                if z.shape != (4,4) or not torch.isfinite(z).all() or (z[:,1:] > z[:,:-1]).any():
                    raise ValueError('Invalid validation logits')
                print('PASS - CPU training step and validation forward pass. No files saved.')
                return
        model.eval()
        with torch.inference_mode():
            z = torch.cat([model(x.to(device)).cpu() for x, _ in valid])
            if not torch.isfinite(z).all() or (z[:,1:] > z[:,:-1]).any():
                raise ValueError('Invalid validation logits')
            pred = predict_grade(z).numpy()
            q = z.sigmoid().numpy()
        stats, report = evaluate(va.grade.to_numpy(), pred)
        stats.update(epoch=epoch, mean_batch_loss=float(np.mean(losses)))
        print(stats, flush=True)
        history.append(stats)
        pd.DataFrame(history).to_csv(out / 'history.csv', index=False)
        if stats['macro_f1'] > best:
            best, stale = stats['macro_f1'], 0
            torch.save(dict(arch='resnet18', mode='ordinal', epoch=epoch, seed=42,
                            score=best, state=model.state_dict()), out / 'best.pt')
            report.update(stats)
            (out / 'metrics.json').write_text(json.dumps(report, indent=2))
            result = va[['image_id','patient_id','grade']].copy()
            result['prediction'] = pred
            result[[f'gt{i}' for i in range(4)]] = q
            result[[f'p{i}' for i in range(5)]] = np.column_stack(
                [1-q[:,0], q[:,:-1]-q[:,1:], q[:,-1]])
            result.to_csv(out / 'validation_predictions.csv', index=False)
        else:
            stale += 1
            if stale >= 4:
                break
    print('Best validation macro F1', best, out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true', help='One CPU update without weights download or saving')
    main(parser.parse_args().smoke)
