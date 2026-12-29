FROM python:3.13-slim-trixie
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2
COPY requirements.txt /
RUN pip install --no-cache-dir --only-binary=:all: -r /requirements.txt
COPY modell /modell
COPY app /app
WORKDIR /app
CMD ["python", "main.py"]
