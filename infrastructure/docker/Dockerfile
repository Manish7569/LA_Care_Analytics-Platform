FROM python:3.11-slim
LABEL maintainer="Manish Reddy" description="L.A. Care AI Clinical Intelligence Platform"
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
HEALTHCHECK --interval=30s CMD curl -f http://localhost:8000/api/summary || exit 1
CMD ["python", "run.py"]
