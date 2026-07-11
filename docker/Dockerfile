# Multi-stage build: dependencies compile once, runtime stays slim.
FROM python:3.12-slim AS builder

WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.12-slim

# Run as a non-root user — container best practice.
RUN useradd --create-home appuser
WORKDIR /home/appuser/app

COPY --from=builder /install /usr/local
COPY --chown=appuser . .

USER appuser
ENV PYTHONUNBUFFERED=1 \
    FLASK_ENV=production

EXPOSE 5000
ENTRYPOINT ["bash", "docker/entrypoint.sh"]
