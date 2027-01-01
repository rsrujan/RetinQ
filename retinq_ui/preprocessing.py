from io import BytesIO
import numpy as np
from PIL import Image, UnidentifiedImageError

def validate(data):
    if not data or len(data)>20*1024**2:
        raise ValueError("Use a nonempty JPEG or PNG up to 20 MiB.")
    try:
        with Image.open(BytesIO(data), formats=["JPEG","PNG"]) as im:
            if im.width*im.height>24000000 or min(im.size)<32 or getattr(im,"n_frames",1)!=1:
                raise ValueError("Use one image, at least 32 px on each side and up to 24 megapixels.")
            im.verify()
    except (OSError, SyntaxError, Image.DecompressionBombError, UnidentifiedImageError) as exc:
        raise ValueError("Unreadable JPEG or PNG.") from exc

def prepare(data):
    validate(data)
    import cv2
    from retinq_demo.prepare import crop_rgb
    from retinq_demo.prepare384 import resize384
    bgr=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if bgr is None or bgr.max()==bgr.min():
        raise ValueError("Unreadable or blank image.")
    crop,_=crop_rgb(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    rgb=resize384(crop)
    if rgb.shape!=(384,384,3) or rgb.dtype!=np.uint8:
        raise ValueError("Unexpected preprocessing output.")
    return rgb
