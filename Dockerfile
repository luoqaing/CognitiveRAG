FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY sample_docs ./sample_docs

RUN pip install --no-cache-dir -e . jieba

EXPOSE 8002
CMD ["python", "-m", "cognitiverag.cli", "serve", "--host", "0.0.0.0", "--port", "8002"]
