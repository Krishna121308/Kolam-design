FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# system libraries needed by OpenCV and CairoSVG
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libcairo2 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
# CPU build of torch first, so requirements.txt does not pull the large CUDA build
RUN pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 5000

# gunicorn is the production server; hosts such as Render set PORT themselves.
# One worker keeps memory low, threads let it serve several requests.
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-5000} --workers 1 --threads 4 --timeout 120 webapp.app:app"]
