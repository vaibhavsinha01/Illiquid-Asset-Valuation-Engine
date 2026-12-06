FROM python:3.11.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir pip==24.3.1 \
    && python -m pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "-m", "src.eval.run"]
