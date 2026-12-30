import argparse
import json
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix, cohen_kappa_score
from .prepare import CACHE, ROOT
from .model import RetinQ, tensor


class Eyes(Dataset):
    def __init__(self, frame, clahe, augment):
        self.rows = list(frame.itertuples())
        self.clahe, self.augment = clahe, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        row = self.rows[i]
        rgb = np.load(CACHE/(str(row.image_id)+'.npy'),allow_pickle=False)
        if self.augment:
            if random.random()<.5:
                rgb = rgb[:,::-1]
            rgb = np.clip(rgb*random.uniform(.9,1.1),0,255).astype('uint8')
        return tensor(rgb,self.clahe), int(row.grade)


def train(arch, mode, epochs, batch, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    df = pd.read_csv(CACHE/'index.csv')
    tr, va = [df[df.split==k] for k in ('training','validation')]
    if set(tr.patient_id)&set(va.patient_id) or df.image_id.duplicated().any():
        raise ValueError('Overlapping patients or duplicate IDs')
    clahe = mode=='clahe'
    train_dl = DataLoader(Eyes(tr,clahe,mode in ('aug','clahe')),batch,shuffle=True)
    val_dl = DataLoader(Eyes(va,clahe,False),batch)
    counts = np.bincount(tr.grade,minlength=5)
    if len(counts)!=5 or min(counts)==0:
        raise ValueError('Expected five training grades')
    weights = torch.tensor(len(tr)/(5*counts),dtype=torch.float32,device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=None if mode=='base' else weights)
    model = RetinQ(arch,pretrained=arch=='resnet18').to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001 if arch=='cnn' else .0001)
    out = ROOT/'models'/f'{arch}-{mode}'
    out.mkdir(exist_ok=True,parents=True)
    best, stale, history = -1,0,[]
    print(arch,mode,device,len(tr),len(va),flush=True)
    for epoch in range(1,epochs+1):
        model.train()
        losses = []
        for x,y in train_dl:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x.to(device)),y.to(device))
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            probs = torch.cat([model(x.to(device)).softmax(1).cpu() for x,_ in val_dl]).numpy()
        pred = probs.argmax(1)
        truth = va.grade.to_numpy()
        report = classification_report(truth,pred,labels=list(range(5)),output_dict=True,zero_division=0)
        score = report['macro avg']['f1-score']
        summary = dict(epoch=epoch,mean_batch_loss=float(np.mean(losses)),macro_f1=score,
                       accuracy=float(np.mean(truth==pred)),grade4_recall=report['4']['recall'],
                       qwk=float(cohen_kappa_score(truth,pred,labels=list(range(5)),weights='quadratic')))
        print(summary,flush=True)
        history.append(summary)
        pd.DataFrame(history).to_csv(out/'history.csv',index=False)
        if score>best:
            best,stale = score,0
            torch.save(dict(arch=arch,mode=mode,state=model.state_dict(),seed=seed,
                            epoch=epoch,score=score),out/'best.pt')
            report.update(summary)
            report['confusion_true_by_predicted'] = confusion_matrix(truth,pred,labels=list(range(5))).tolist()
            (out/'metrics.json').write_text(json.dumps(report,indent=2))
            result = va.copy()
            result['prediction'] = pred
            result[[f'p{i}' for i in range(5)]] = probs
            result.to_csv(out/'validation_predictions.csv',index=False)
        else:
            stale += 1
            if stale>=4:
                break
    print('Best validation macro F1',best,out)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--suite',action='store_true')
    p.add_argument('--arch',choices=['cnn','resnet18'],default='cnn')
    p.add_argument('--mode',choices=['base','weighted','aug','clahe'],default='aug')
    a = p.parse_args()
    if min(a.epochs,a.batch)<1:
        p.error('Positive epochs and batch required')
    experiments = [('cnn',m) for m in ('base','weighted','aug','clahe')]+[('resnet18','aug')]
    for arch, mode in experiments if a.suite else [(a.arch,a.mode)]:
        train(arch,mode,a.epochs,a.batch)
