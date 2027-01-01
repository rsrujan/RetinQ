import numpy as np
from PIL import Image

def overlay(rgb,cam):
    if cam.shape!=(12,12) or not np.isfinite(cam).all() or cam.min()<0 or cam.max()>1.00001:
        raise ValueError("Invalid activation map.")
    if cam.max()==0:
        return None
    h=np.asarray(Image.fromarray(cam.astype("float32")).resize((384,384),Image.Resampling.BILINEAR))
    tint=np.stack([np.ones_like(h),h**2,.12*h],axis=-1)*255
    alpha=.72*h[...,None]
    return np.clip(rgb*(1-alpha)+tint*alpha,0,255).astype(np.uint8)
