FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
COPY retinq_demo/requirements-extra.txt .
RUN pip install --no-cache-dir -r requirements-extra.txt opencv-python-headless==5.1.0.95 pillow
COPY src/data/retina_crop.py src/data/
COPY retinq_demo/*.py retinq_demo/index.html retinq_demo/
ENV RETINQ_MODEL=/weights/best.pt PYTHONDONTWRITEBYTECODE=1
USER 10001
CMD ["sh","-c","exec python -m uvicorn retinq_demo.server:app --host 0.0.0.0 --port ${PORT:-8000} --no-access-log"]
