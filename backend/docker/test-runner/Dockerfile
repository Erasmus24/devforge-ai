
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

# Install the supported testing stack.
RUN pip install --no-cache-dir \
    pytest \
    fastapi \
    httpx

# Create a non-root execution user.
RUN useradd --create-home --uid 10001 runner

WORKDIR /workspace

USER runner

CMD ["python", "-m", "pytest", "-q", "--disable-warnings", "--maxfail=5", "-p", "no:cacheprovider"]
