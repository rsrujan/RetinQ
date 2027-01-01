import hashlib
from pathlib import Path
import numpy as np
from retinq_ui.consistency import combine
from retinq_ui.preprocessing import prepare
from retinq_ui.explainability import overlay

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"models/resnet18-384"
SHA="3577be2895255ddd977309de976efae8f373d08fa33468414be014351afdcafa"

def load():
    import torch
    from retinq_demo.model import RetinQ
    torch.set_num_threads(4)
    with (RUN/"best.pt").open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA:
            raise ValueError("Expected the verified G checkpoint.")
        f.seek(0)
        ck=torch.load(f,map_location="cpu",weights_only=True)
    if (ck["arch"],ck["mode"],ck["epoch"])!=("resnet18","aug",4):
        raise ValueError("Unexpected checkpoint metadata.")
    model=RetinQ("resnet18",pretrained=False)
    model.load_state_dict(ck["state"],strict=True)
    return model.eval()

def view(model,rgb):
    import torch
    from retinq_demo.model import tensor,explain
    with torch.enable_grad():
        scores,cam=explain(model,tensor(rgb,False).unsqueeze(0))
    if len(scores)!=5 or not np.isfinite(scores).all() or not np.isclose(sum(scores),1):
        raise ValueError("Invalid model output.")
    return dict(grade=int(np.argmax(scores)),rgb=rgb,overlay=overlay(rgb,cam))

def predict(model,first,second):
    a,b=prepare(first),prepare(second)
    if np.array_equal(a,b):
        raise ValueError("The processed images are identical. Choose two different views.")
    views=[view(model,a),view(model,b)]
    grade,gap,status=combine(*(v["grade"] for v in views))
    return dict(grade=grade,gap=gap,status=status,views=views)

def example():
    """First discordant validation pair, using Experiment J ordering."""
    import pandas as pd
    from retinq_demo.multiview import pair
    from retinq_demo.prepare import records
    rows=pd.read_csv(RUN/"validation_predictions.csv").set_index("image_id").sort_index()
    a,b,y=pair(rows)
    p=rows.prediction.to_numpy(int)
    i=int(np.flatnonzero(p[a]!=p[b])[0])
    ids=[rows.index[a[i]],rows.index[b[i]]]
    files={r.image_id:path for split,r,path in records() if split=="validation" and r.image_id in ids}
    return [files[k].read_bytes() for k in ids], [int(p[a[i]]),int(p[b[i]])],int(y[i])

if __name__=="__main__":
    data,expected,reference=example()
    result=predict(load(),*data)
    got=[v["grade"] for v in result["views"]]
    if got!=expected or got!=[3,0] or reference!=4 or result["grade"]!=3 or result["gap"]!=3:
        raise RuntimeError(f"Different validation result: {got}, expected {expected}, reference {reference}")
    if any(v["overlay"] is None for v in result["views"]):
        raise RuntimeError("Expected two nonempty Grad-CAM maps.")
    print("PASS | views 3 and 0 | G_max 3 | gap 3 | reference 4 | two overlays")
