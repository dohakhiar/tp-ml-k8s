FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY train.py .
RUN useradd -u 10001 -m trainer
USER 10001
# Une tache qui se termine : parfaite pour un Job Kubernetes
CMD ["python", "train.py"]
