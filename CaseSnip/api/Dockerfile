# CaseSnip model service. CPU only; the three models use about 2 GB of memory once loaded.
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf \
    OMP_NUM_THREADS=2 \
    TOKENIZERS_PARALLELISM=false

RUN useradd -m -u 1000 user
WORKDIR /app

# the CPU build of torch comes from the PyTorch index, everything else from PyPI
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir "torch==2.6.0+cpu" --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
 && pip install --no-cache-dir -r requirements.txt

# put the base encoder in the image so that a cold start needs no download
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('law-ai/InLegalBERT')" \
 && chown -R user /opt/hf

# the model files get their own layer, so a code change does not upload them again
COPY --chown=user weights/ weights/
COPY --chown=user . .
USER user
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

EXPOSE 7860
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1", "--proxy-headers", "--forwarded-allow-ips", "*"]
