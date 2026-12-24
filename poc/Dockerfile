FROM python:3.11-slim
WORKDIR /app

ENV PYTHONUNBUFFERED=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --no-cache-dir numpy torch --extra-index-url https://pytorch.org
COPY corpus.py model.py trainer.py metering.py verify.py ./
CMD ["python", "verify.py"]
