FROM python:3.14-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend ./backend
ENV PYTHONPATH=/app/backend
RUN useradd --create-home app && mkdir -p /app/data && chown app /app/data
USER app
ENTRYPOINT ["python", "-m", "cli"]
