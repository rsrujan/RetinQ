"""From the RetinQ root run python path/to/verify_g.py."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, cohen_kappa_score

ROOT = Path.cwd()
RUN = ROOT / 'models/resnet18-384'
LABELS = list(range(5))


def align(local, saved):
    for frame in (local, saved):
        if len(frame) != 400 or frame.image_id.nunique() != 400:
            raise ValueError('Expected 400 unique validation image IDs in each file')
    local = local.set_index('image_id')
    saved = saved.set_index('image_id')
    if set(local.index) != set(saved.index):
        raise ValueError('Validation image IDs differ')
    saved = saved.loc[local.index]
    for col in ['patient_id','grade']:
        if not np.array_equal(local[col],saved[col]):
            raise ValueError('Mismatched '+col)
    if local.patient_id.nunique()!=100 or not local.grade.isin(LABELS).all():
        raise ValueError('Unexpected validation patients or grades')
    return local.reset_index(), saved.reset_index()


def report(frame, saved, probs, metrics, history, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    remote = saved[[f'p{i}' for i in LABELS]].to_numpy()
    for p in (remote,probs):
        if (p<0).any() or (p>1).any() or p.shape != (400,5) or not np.isfinite(p).all() or not np.allclose(p.sum(1),1,atol=1e-5):
            raise ValueError('Invalid class scores')
    y = frame.grade.to_numpy()
    pred = probs.argmax(1)
    ref = saved.prediction.to_numpy()
    if not np.array_equal(ref,remote.argmax(1)):
        raise ValueError('Colab predictions and scores disagree')
    cm = confusion_matrix(y,pred,labels=LABELS)
    if not np.array_equal(confusion_matrix(y,ref,labels=LABELS),metrics['confusion_true_by_predicted']):
        raise ValueError('Colab confusion matrix differs from metrics.json')
    stats = classification_report(y,pred,labels=LABELS,zero_division=0,output_dict=True)
    result = dict(accuracy=float((pred==y).mean()),macro_f1=stats['macro avg']['f1-score'],
                  grade4_recall=stats['4']['recall'],
                  qwk=float(cohen_kappa_score(y,pred,labels=LABELS,weights='quadratic')))
    delta = np.abs(probs-remote).max(axis=1)
    print('Matching predictions:',int((pred==ref).sum()),'/ 400')
    print('Largest absolute score difference:',float(delta.max()))
    print(pd.DataFrame({'CPU':result,'Colab':{k:metrics[k] for k in result}}).round(6))
    print(classification_report(y,pred,labels=LABELS,digits=4,zero_division=0))
    print('Rows = true grade, columns = predicted grade')
    print(cm)
    print('Actual grade 4 predicted as grades 0 to 4:',cm[4].tolist())
    out.mkdir(parents=True, exist_ok=True)
    frame.assign(colab=ref,cpu=pred,max_score_difference=delta).to_csv(out/'cpu_comparison.csv',index=False)
    (out/'cpu_metrics.json').write_text(json.dumps(dict(result,per_class=stats,matrix=cm.tolist()),indent=2))
    fig,axes = plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
    fig.suptitle('RetinQ   /   ResNet18    •    Validation audit',fontsize=17,weight='bold')
    a,b,c = axes
    a.plot(history.epoch,history.mean_batch_loss,'o-',color='#0c747c')
    a.set_title('Training loss per epoch')
    for key,name,color in [('macro_f1','Macro F1','#087e83'),('accuracy','Accuracy','#384da4'),('grade4_recall','Grade 4 recall','#bb5416')]:
        b.plot(history.epoch,history[key],'.-',label=name,color=color)
    b.set_title('Colab validation scores')
    b.set_ylim(0,1)
    b.legend(fontsize=8,loc='lower left')
    for ax in (a,b):
        ax.axvline(metrics['epoch'],ls='--',color='gray')
        ax.set_xlabel('Epoch   •   dashed line marks selected checkpoint')
        ax.grid(alpha=.15)
    c.imshow(cm,cmap='Blues')
    c.set(xticks=LABELS,yticks=LABELS,xlabel='Predicted grade',ylabel='True grade',title='CPU predictions  /  400 images')
    for (i,j),n in np.ndenumerate(cm):
        c.text(j,i,str(n),ha='center',va='center',color='white' if n>cm.max()*.55 else '#102e46')
    fig.savefig(out/'validation_audit.png',dpi=160)
    plt.close(fig)
    print('Saved reports in',out)
    if not np.array_equal(pred, ref) or not all(np.isclose(v, metrics[k],atol=1e-6) for k,v in result.items()):
        raise SystemExit('Review differences in CPU labels or metrics.')
    print('PASS - labels and reported metrics reproduced on CPU.')


def main():
    import torch
    import sys
    sys.path.insert(0,str(ROOT))
    from retinq_demo.model import RetinQ
    from retinq_demo import train
    CACHE = ROOT / 'data/processed/retinq384'
    train.CACHE = CACHE
    Eyes = train.Eyes
    config = json.loads((RUN/'config.json').read_text())
    if config['resolution'] != 384 or config['cache'] != 'retinq384':
        raise ValueError('Expected Experiment G config')
    torch.set_num_threads(4)
    df = pd.read_csv(CACHE/'index.csv')
    frame,saved = align(df[df.split=='validation'],pd.read_csv(RUN/'validation_predictions.csv'))
    if set(frame.patient_id)&set(df.loc[df.split=='training','patient_id']):
        raise ValueError('Patient overlap detected')
    metrics = json.loads((RUN/'metrics.json').read_text())
    history = pd.read_csv(RUN/'history.csv')
    if history.epoch.tolist()!=list(range(1,9)) or metrics['epoch']!=4 or not np.isclose(history.macro_f1.max(),metrics['macro_f1']) or not np.isclose(history.iloc[3].macro_f1,metrics['macro_f1']):
        raise ValueError('Expected eight epochs and best macro F1 at epoch 4')
    print('Checking epoch 4 on 400 validation images',flush=True)
    ck = torch.load(RUN/'best.pt',map_location='cpu',weights_only=True)
    if (ck['arch'],ck['mode'],ck['epoch'])!=('resnet18','aug',metrics['epoch']) or not np.isclose(ck['score'],metrics['macro_f1']):
        raise ValueError('Unexpected checkpoint or metrics')
    net = RetinQ('resnet18',pretrained=False)
    net.load_state_dict(ck['state'])
    net.eval()
    loader = torch.utils.data.DataLoader(Eyes(frame,False,False),batch_size=8,shuffle=False)
    chunks = []
    with torch.inference_mode():
        for i,(x,_) in enumerate(loader,1):
            if tuple(x.shape[1:]) != (3,384,384):
                raise ValueError(f'Unexpected batch shape {x.shape}')
            chunks.append(net(x).softmax(1).numpy())
            if i%5==0:
                print('CPU validation:',i,'/',len(loader),'batches',flush=True)
    report(frame,saved,np.concatenate(chunks),metrics,history,RUN/'audit')


if __name__=='__main__':
    main()
