
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir pytest

RUN useradd --create-home --uid 10001 runner

WORKDIR /workspace

USER runner

CMD ["python", "-m", "pytest", "-q", "--disable-warnings", "--maxfail=5", "-p", "no:cacheprovider"]
