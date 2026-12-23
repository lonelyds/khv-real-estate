FROM python:3.12-slim
WORKDIR /app
ENV PORT=7860 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY newproj_test.py index.html ./
COPY models/ ./models/
EXPOSE 7860
CMD ["python", "newproj_test.py"]
