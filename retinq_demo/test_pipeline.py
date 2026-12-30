import numpy as np
import torch
from fastapi.testclient import TestClient
from . import server
from .model import RetinQ, explain
from .prepare import fit, preprocess


def test_padding():
    x = fit(np.full((100,200,3),120,np.uint8))
    assert x.shape==(256,256,3)
    assert not x[:64].any() and not x[192:].any() and (x[64:192]==120).all()


def test_blank():
    assert preprocess(np.zeros((300,300,3),np.uint8))[1].reason=='review_no_contour'


def test_no_model(monkeypatch):
    monkeypatch.setattr(server,'model',None)
    with TestClient(server.app) as client:
        assert client.get('/').status_code==200
        assert client.get('/health').json()=={'ready':False}
        assert client.post('/predict',content=b'abc').status_code==503


def test_both_networks():
    for arch in ['cnn','resnet18']:
        scores,heat=explain(RetinQ(arch).eval(),torch.rand(1,3,256,256))
        assert len(scores)==5 and abs(sum(scores)-1)<1e-5
        assert heat.ndim==2 and np.isfinite(heat).all()
